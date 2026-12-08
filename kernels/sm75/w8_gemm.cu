// HyperInkling, Turing (sm75): the INT8 W8A16 linears (ops/linear_w8.py) at decode and
// verify size (1-8 rows, and 9-64 for several requests: `w8_gemm_rows_kernel`, at the
// end) on the fp16 tensor cores. Triton emits no tensor-core MMA for
// sm75, so `_w8_gemv_kernel` does every multiply-add on the FMA units: at 5-8 rows
// (a verify step) it is compute bound at ~270 GB/s of the card's ~600.
//
// `mma.sync.m16n8k8` (f16 inputs, f32 accumulators) with the weight as the A operand:
// 16 output channels by 8 inputs per instruction, the rows of x (up to 8 tokens) as the
// N side. The int8 codes become fp16 exactly (|code| <= 127): byte_perm under 0x64 gives
// 1024 + (code + 128), minus 1152. Each 128-input group sums into fresh accumulators that
// are then scaled by the group's bf16 scale (fp32) and added to the running sum, so
// products and scales stay in fp32 as in the Triton kernel; only the summation order
// differs.
//
// K order inside a group: lane (g, t) of the mma fragments (g = lane / 4, t = lane % 4)
// reads 32 contiguous bytes of channels g and g + 8 and the 32 matching fp16 of token g;
// step j of the 16 mmas uses its pair j. A k permutation applied to both operands leaves
// the dot product unchanged, and every load is 16 contiguous bytes.
//
// A block is S warps on one tile of 16 channels: warp w takes groups w, w + S, ...,
// and the warps' sums are added in warp order through shared memory (fixed order: the
// same input gives the same output, bit for bit). Tiles never cross a segment: columns
// [0, c1) take x rows [0, M), [c1, c2) rows [M, 2M), [c2, N) rows [2M, 3M) (a full
// layer's q side, k and v from three inputs in one launch).
//
//   scripts/build-sm75-kernels.sh        # with rel_attention.cu, venv/hyperinkling_sm75.so
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct W8Args {
  const void* x;      // fp16 (bf16: y_fp32 & 4) [segments * M, K], row stride stride_x
  const int8_t* w;    // [N, K], row stride stride_w
  const uint16_t* s;  // bf16 [N, K / 128], row stride stride_s
  void* y;            // fp16, fp32 or bf16 [M, N], row stride stride_y
  int64_t stride_x, stride_w, stride_s, stride_y;
  int m, n, k;
  int c1, c2;      // segment starts (n: no segment)
  int tiles1, tiles2;  // first tile of segments 1 and 2
  int y_fp32;  // y: 0 fp16, 1 fp32, 2 bf16; + 4: x is bf16, converted as it is read
};

// Split K across blocks (1-8 rows of a matrix of few 16-channel tiles and many inputs,
// such as Qwen4's hyper-connection down projection, 272 x 8192: 17 blocks leave most SMs
// idle). Block (tile, z) takes the groups z * warps + w, then every warps * ksplit; each
// block's sums go to `partial`, and the last block of a tile to arrive adds them in z
// order (the same bits whichever block is last) and zeroes the tile's count again.
struct W8Split {
  int ksplit;       // blocks a tile along K (blockIdx.y); 1: none
  float* partial;   // [ksplit, tiles, 32 * 4]
  unsigned* count;  // [tiles], zero between calls
  // Channels below act_channels store silu(v * act_scale) of their product v rounded
  // to bf16 (a hyper-connection's down projection and its _hc_silu_kernel); 0: none.
  int act_channels;
  float act_scale;
};

#define GROUP 128
#define MAX_WARPS 8

__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t biased, uint32_t sel) {
  // `biased` = codes ^ 0x80808080; two of its bytes under 0x64: 1024 + code + 128.
  uint32_t r = __byte_perm(biased, 0x64646464u, sel);
  const uint32_t magic = 0x64806480u;  // 1152, 1152
  uint32_t out;
  asm("sub.f16x2 %0, %1, %2;" : "=r"(out) : "r"(r), "r"(magic));
  return out;
}

__device__ __forceinline__ void mma_m16n8k8(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ float bf16_to_float(uint16_t bits) {
  return __uint_as_float((uint32_t)bits << 16);
}

// Two bf16 as two fp16, rounded to nearest even (torch's cast).
template <bool XBF16>
__device__ __forceinline__ uint32_t x_pair(uint32_t v) {
  if (!XBF16) return v;
  const __half lo = __float2half_rn(__uint_as_float(v << 16));
  const __half hi = __float2half_rn(__uint_as_float(v & 0xffff0000u));
  return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

__device__ __forceinline__ void store(const W8Args& a, int64_t off, float value) {
  const int type = a.y_fp32 & 3;
  if (type == 1) {
    ((float*)a.y)[off] = value;
  } else if (type == 2) {  // round to nearest even, as torch's cast
    const uint32_t bits = __float_as_uint(value);
    ((uint16_t*)a.y)[off] = (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  } else {
    ((__half*)a.y)[off] = __float2half_rn(value);
  }
}

// One warp's sums for the tile of 16 channels from ch0 (segment `seg`, channels below
// `hi`): its 128-input groups first, first + step, ... in that order, into acc.
template <bool XBF16>
__device__ __forceinline__ void w8_warp_sums(const W8Args& a, int seg, int ch0, int hi,
                                             int first, int step, float acc[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int chA = min(ch0 + g, hi - 1), chB = min(ch0 + g + 8, hi - 1);
  const int8_t* wA = a.w + (int64_t)chA * a.stride_w + t * 32;
  const int8_t* wB = a.w + (int64_t)chB * a.stride_w + t * 32;
  const bool has_x = g < a.m;
  const __half* xg = (const __half*)a.x + (int64_t)(seg * a.m + (has_x ? g : 0)) * a.stride_x + t * 32;
  const uint16_t* sA = a.s + (int64_t)chA * a.stride_s;
  const uint16_t* sB = a.s + (int64_t)chB * a.stride_s;
  const int groups = a.k / GROUP;
  for (int grp = first; grp < groups; grp += step) {
    const int k0 = grp * GROUP;
    uint4 wa0 = __ldg((const uint4*)(wA + k0)), wa1 = __ldg((const uint4*)(wA + k0 + 16));
    uint4 wb0 = __ldg((const uint4*)(wB + k0)), wb1 = __ldg((const uint4*)(wB + k0 + 16));
    uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0, x2 = x0, x3 = x0;
    if (has_x) {
      const uint4* xp = (const uint4*)(xg + k0);
      x0 = __ldg(xp), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
    }
    const float scA = bf16_to_float(__ldg(sA + grp)), scB = bf16_to_float(__ldg(sB + grp));
    const uint32_t wa[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};
    const uint32_t wb[8] = {wb0.x, wb0.y, wb0.z, wb0.w, wb1.x, wb1.y, wb1.z, wb1.w};
    const uint32_t xs[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                             x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint32_t ua = wa[i] ^ 0x80808080u, ub = wb[i] ^ 0x80808080u;
      mma_m16n8k8(c, i8x2_to_h2(ua, 0x5140), i8x2_to_h2(ub, 0x5140), x_pair<XBF16>(xs[2 * i]));
      mma_m16n8k8(c, i8x2_to_h2(ua, 0x5342), i8x2_to_h2(ub, 0x5342),
                  x_pair<XBF16>(xs[2 * i + 1]));
    }
    acc[0] += c[0] * scA;
    acc[1] += c[1] * scA;
    acc[2] += c[2] * scB;
    acc[3] += c[3] * scB;
  }
}

// A product rounded to bf16 as `store` rounds it, back in fp32.
__device__ __forceinline__ float bf16_round(float v) {
  const uint32_t bits = __float_as_uint(v);
  return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// `mask` (or null): one byte per tile of 16 channels; a tile whose byte is 0 reads no
// weight and gives -inf (a draft's argmax over part of a vocabulary).
template <bool XBF16>
__global__ void __launch_bounds__(MAX_WARPS * 32)
    w8_gemm_kernel(W8Args a, const uint8_t* mask, W8Split sp) {
  __shared__ float red[MAX_WARPS - 1][32][4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  if (mask && !mask[blockIdx.x]) {
    if (warp == 0) {
      for (int i = 0; i < 4; i++) {
        const int ch = blockIdx.x * 16 + g + (i >= 2 ? 8 : 0), tok = 2 * t + (i & 1);
        if (ch < a.n && tok < a.m) store(a, (int64_t)tok * a.stride_y + ch, -INFINITY);
      }
    }
    return;
  }
  // The tile's segment and channel range.
  int tile = blockIdx.x, seg = 0, lo = 0, hi = a.c1;
  if (tile >= a.tiles2) {
    seg = 2, tile -= a.tiles2, lo = a.c2, hi = a.n;
  } else if (tile >= a.tiles1) {
    seg = 1, tile -= a.tiles1, lo = a.c1, hi = a.c2;
  }
  const int ch0 = lo + tile * 16;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  w8_warp_sums<XBF16>(a, seg, ch0, hi, blockIdx.y * warps + warp, warps * gridDim.y, acc);
  if (warp > 0) {
    for (int i = 0; i < 4; i++) red[warp - 1][lane][i] = acc[i];
  }
  __syncthreads();
  if (warp > 0) return;
  for (int w = 1; w < warps; w++)
    for (int i = 0; i < 4; i++) acc[i] += red[w - 1][lane][i];
  if (sp.ksplit > 1) {
    float* mine = sp.partial + ((int64_t)blockIdx.y * gridDim.x + blockIdx.x) * 128 + lane * 4;
    for (int i = 0; i < 4; i++) mine[i] = acc[i];
    __threadfence();
    unsigned last = 0;
    if (lane == 0) last = atomicAdd(sp.count + blockIdx.x, 1u) == (unsigned)sp.ksplit - 1;
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    for (int i = 0; i < 4; i++) acc[i] = 0.f;
    for (int z = 0; z < sp.ksplit; z++) {
      const float* theirs = sp.partial + ((int64_t)z * gridDim.x + blockIdx.x) * 128 + lane * 4;
      for (int i = 0; i < 4; i++) acc[i] += __ldcg(theirs + i);  // from L2, not a stale L1
    }
    if (lane == 0) sp.count[blockIdx.x] = 0;
  }
  // c0, c1: channel g, tokens 2t, 2t + 1; c2, c3: channel g + 8.
  for (int i = 0; i < 4; i++) {
    const int ch = ch0 + g + (i >= 2 ? 8 : 0), tok = 2 * t + (i & 1);
    if (ch >= hi || tok >= a.m) continue;
    const int64_t off = (int64_t)tok * a.stride_y + ch;
    float v = acc[i];
    if (ch < sp.act_channels) {
      v = bf16_round(v) * sp.act_scale;
      v = v * (1.f / (1.f + __expf(-v)));
    }
    store(a, off, v);
  }
}

// Qwen4's hyper-connection at decode (1-8 rows): the up projection (int8 [hc * H, rank])
// and the gated mix over its hc streams in one launch, without the gate in memory.
// Block j makes output channels [16 j, 16 j + 16); warp s sums stream s's tile (up
// channels s * H + 16 j ...) over all its groups in order, which is how the two-warp
// launch of hi_sm75_w8_gemm adds them (the same bits), rounds the gate to bf16 as that
// launch stores it, and weighs xn by its sigmoid. Warp 0 adds the streams in order and
// divides by hc, the order of _hc_gate_mix_kernel. `out16` (or null): the same values in
// fp16 as well, which is what the bf16 tensor's cast gives (Marlin's experts take fp16
// rows on Turing: the cast's launch is saved).
struct HcMix {
  const uint16_t* xn;  // bf16 [M, hc * H], row stride stride_xn
  uint16_t* out;       // bf16 [M, H], row stride stride_out
  int64_t stride_xn, stride_out;
  int hc, hidden;
};

template <bool XBF16>
__global__ void __launch_bounds__(MAX_WARPS * 32)
    w8_hc_up_mix_kernel(W8Args a, HcMix m, __half* out16) {
  __shared__ float part[MAX_WARPS][32][4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3, col = blockIdx.x * 16;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  w8_warp_sums<XBF16>(a, 0, warp * m.hidden + col, a.n, 0, 1, acc);
  for (int i = 0; i < 4; i++) {
    const int c = col + g + (i >= 2 ? 8 : 0), tok = 2 * t + (i & 1);
    float p = 0.f;
    if (c < m.hidden && tok < a.m) {
      const float gate = bf16_round(acc[i]);
      const float x = bf16_to_float(m.xn[(int64_t)tok * m.stride_xn + warp * m.hidden + c]);
      p = (1.f / (1.f + __expf(-gate))) * x;
    }
    part[warp][lane][i] = p;
  }
  __syncthreads();
  if (warp > 0) return;
  for (int i = 0; i < 4; i++) {
    const int c = col + g + (i >= 2 ? 8 : 0), tok = 2 * t + (i & 1);
    if (c >= m.hidden || tok >= a.m) continue;
    float s = 0.f;
    for (int w = 0; w < m.hc; w++) s += part[w][lane][i];
    const uint32_t bits = __float_as_uint(s / (float)m.hc);
    const uint16_t bf = (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    m.out[(int64_t)tok * m.stride_out + c] = bf;
    if (out16) out16[(int64_t)tok * m.stride_out + c] = __float2half_rn(bf16_to_float(bf));
  }
}

// 9-64 rows (a verify step of several requests): the same tile, weight operand, scales
// and warp split, with the rows in TG groups of 8 as TG N sides. A group of 128 inputs
// converts its weights once and runs TG * 16 mmas; each row group has its own fp32 sums,
// so a row's result is the 1-8 row kernel's for that row (same operations, same order).
// 2080 Ti against the Triton GEMV, L2-cold: 2.0-2.7x at 12-64 rows (qkvr at 30 rows
// 254 -> 97 us, the LM head 6.5 -> 2.1 ms). From 40 rows the rows of x, read again by
// every 16-channel tile, are the limit (one block an SM at 138+ registers): staging them
// in shared memory for several tiles is what is left.
template <int TG, bool XBF16>
__global__ void __launch_bounds__(MAX_WARPS * 32) w8_gemm_rows_kernel(W8Args a) {
  __shared__ float red[MAX_WARPS - 1][32][4 * TG];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int tile = blockIdx.x, seg = 0, lo = 0, hi = a.c1;
  if (tile >= a.tiles2) {
    seg = 2, tile -= a.tiles2, lo = a.c2, hi = a.n;
  } else if (tile >= a.tiles1) {
    seg = 1, tile -= a.tiles1, lo = a.c1, hi = a.c2;
  }
  const int ch0 = lo + tile * 16;
  const int chA = min(ch0 + g, hi - 1), chB = min(ch0 + g + 8, hi - 1);
  const int8_t* wA = a.w + (int64_t)chA * a.stride_w + t * 32;
  const int8_t* wB = a.w + (int64_t)chB * a.stride_w + t * 32;
  const __half* x0 = (const __half*)a.x + (int64_t)(seg * a.m) * a.stride_x + t * 32;
  const uint16_t* sA = a.s + (int64_t)chA * a.stride_s;
  const uint16_t* sB = a.s + (int64_t)chB * a.stride_s;

  float acc[TG][4];
#pragma unroll
  for (int tg = 0; tg < TG; tg++) acc[tg][0] = acc[tg][1] = acc[tg][2] = acc[tg][3] = 0.f;
  const int groups = a.k / GROUP;
  for (int grp = warp; grp < groups; grp += warps) {
    const int k0 = grp * GROUP;
    uint4 wa0 = __ldg((const uint4*)(wA + k0)), wa1 = __ldg((const uint4*)(wA + k0 + 16));
    uint4 wb0 = __ldg((const uint4*)(wB + k0)), wb1 = __ldg((const uint4*)(wB + k0 + 16));
    const float scA = bf16_to_float(__ldg(sA + grp)), scB = bf16_to_float(__ldg(sB + grp));
    const uint32_t wa[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};
    const uint32_t wb[8] = {wb0.x, wb0.y, wb0.z, wb0.w, wb1.x, wb1.y, wb1.z, wb1.w};
    uint32_t ha[16], hb[16];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint32_t ua = wa[i] ^ 0x80808080u, ub = wb[i] ^ 0x80808080u;
      ha[2 * i] = i8x2_to_h2(ua, 0x5140), hb[2 * i] = i8x2_to_h2(ub, 0x5140);
      ha[2 * i + 1] = i8x2_to_h2(ua, 0x5342), hb[2 * i + 1] = i8x2_to_h2(ub, 0x5342);
    }
#pragma unroll
    for (int tg = 0; tg < TG; tg++) {
      const int row = tg * 8 + g;
      uint4 x[4] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0),
                    make_uint4(0, 0, 0, 0)};
      if (row < a.m) {
        const uint4* xp = (const uint4*)(x0 + (int64_t)row * a.stride_x + k0);
        x[0] = __ldg(xp), x[1] = __ldg(xp + 1), x[2] = __ldg(xp + 2), x[3] = __ldg(xp + 3);
      }
      const uint32_t xs[16] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w,
                               x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
      float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 16; i++) mma_m16n8k8(c, ha[i], hb[i], x_pair<XBF16>(xs[i]));
      acc[tg][0] += c[0] * scA;
      acc[tg][1] += c[1] * scA;
      acc[tg][2] += c[2] * scB;
      acc[tg][3] += c[3] * scB;
    }
  }
  if (warp > 0) {
#pragma unroll
    for (int tg = 0; tg < TG; tg++)
      for (int i = 0; i < 4; i++) red[warp - 1][lane][tg * 4 + i] = acc[tg][i];
  }
  __syncthreads();
  if (warp > 0) return;
#pragma unroll
  for (int tg = 0; tg < TG; tg++) {
    for (int w = 1; w < warps; w++)
      for (int i = 0; i < 4; i++) acc[tg][i] += red[w - 1][lane][tg * 4 + i];
    for (int i = 0; i < 4; i++) {
      const int ch = ch0 + g + (i >= 2 ? 8 : 0), tok = tg * 8 + 2 * t + (i & 1);
      if (ch >= hi || tok >= a.m) continue;
      const int64_t off = (int64_t)tok * a.stride_y + ch;
      store(a, off, acc[tg][i]);
    }
  }
}

extern "C" {
// 0 or a CUDA error. `warps`: 1-8, the K split of a tile. Up to 64 rows; with a tile
// `mask` (see w8_gemm_kernel) up to 8, in one segment.
int hi_sm75_w8_gemm_masked(const W8Args* a, const uint8_t* mask, int warps, void* stream) {
  if (a->m < 1 || a->m > 64 || a->k % GROUP || warps < 1 || warps > MAX_WARPS) return -1;
  if (mask && (a->m > 8 || a->c1 != a->n)) return -1;
  const int tiles = a->tiles2 + (a->n - a->c2 + 15) / 16;
  const cudaStream_t st = (cudaStream_t)stream;
  const W8Split none = {1, nullptr, nullptr, 0, 0.f};
#define LAUNCH(XB) \
  switch ((a->m + 7) / 8) { \
    case 1: w8_gemm_kernel<XB><<<tiles, warps * 32, 0, st>>>(*a, mask, none); break; \
    case 2: w8_gemm_rows_kernel<2, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    case 3: w8_gemm_rows_kernel<3, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    case 4: w8_gemm_rows_kernel<4, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    case 5: w8_gemm_rows_kernel<5, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    case 6: w8_gemm_rows_kernel<6, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    case 7: w8_gemm_rows_kernel<7, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
    default: w8_gemm_rows_kernel<8, XB><<<tiles, warps * 32, 0, st>>>(*a); break; \
  }
  if (a->y_fp32 & 4) {
    LAUNCH(true)
  } else {
    LAUNCH(false)
  }
#undef LAUNCH
  return (int)cudaGetLastError();
}
int hi_sm75_w8_gemm(const W8Args* a, int warps, void* stream) {
  return hi_sm75_w8_gemm_masked(a, nullptr, warps, stream);
}
// 0 or a CUDA error. 1-8 rows in one segment, K split over `sp->ksplit` blocks a tile
// (W8Split); with ksplit 1 the same as hi_sm75_w8_gemm.
int hi_sm75_w8_gemm_split(const W8Args* a, const W8Split* sp, int warps, void* stream) {
  if (a->m < 1 || a->m > 8 || a->k % GROUP || warps < 1 || warps > MAX_WARPS) return -1;
  if (a->c1 != a->n || sp->ksplit < 1 || (sp->ksplit > 1 && (!sp->partial || !sp->count)))
    return -1;
  const dim3 grid((a->n + 15) / 16, sp->ksplit);
  const cudaStream_t st = (cudaStream_t)stream;
  if (a->y_fp32 & 4)
    w8_gemm_kernel<true><<<grid, warps * 32, 0, st>>>(*a, nullptr, *sp);
  else
    w8_gemm_kernel<false><<<grid, warps * 32, 0, st>>>(*a, nullptr, *sp);
  return (int)cudaGetLastError();
}
// 0 or a CUDA error. 1-8 rows (x: the low-rank input, a->y unused); a->n is
// m->hc * m->hidden and m->hidden a multiple of 16 (HcMix). `out16` (or null): an fp16
// copy of the output, with the output's row stride.
int hi_sm75_w8_hc_up_mix_copy(const W8Args* a, const HcMix* m, void* out16, void* stream) {
  if (a->m < 1 || a->m > 8 || a->k % GROUP || m->hc < 1 || m->hc > MAX_WARPS ||
      m->hidden % 16 || a->n != m->hc * m->hidden)
    return -1;
  const cudaStream_t st = (cudaStream_t)stream;
  __half* h = (__half*)out16;
  if (a->y_fp32 & 4)
    w8_hc_up_mix_kernel<true><<<m->hidden / 16, m->hc * 32, 0, st>>>(*a, *m, h);
  else
    w8_hc_up_mix_kernel<false><<<m->hidden / 16, m->hc * 32, 0, st>>>(*a, *m, h);
  return (int)cudaGetLastError();
}
int hi_sm75_w8_hc_up_mix(const W8Args* a, const HcMix* m, void* stream) {
  return hi_sm75_w8_hc_up_mix_copy(a, m, nullptr, stream);
}
int hi_sm75_w8_abi(void) { return 2; }
}

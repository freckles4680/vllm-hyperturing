// Turing (sm75): the gated delta rule's chunks (Qwen's linear attention) on the fp16
// tensor cores: flash-linear-attention's `chunk_gated_delta_rule_fwd_kernel_h_blockdim64`
// and `chunk_fwd_kernel_o` in one kernel. Triton runs their dots as FMAs on sm75.
//
// Same contract for K = V = 128, chunks of 64, g without gk, natural exp. Per chunk:
//   v_new = u - w h^T                                   (h: the state entering the chunk)
//   o     = (q h^T exp(g) + tril(q k^T exp(g_i - g_j)) v_new) scale
//   h     = h exp(g_last) + (v_new exp(g_last - g))^T k
// All of it in registers. A warp owns 16 rows of one head's state (V) for the whole
// sequence, as the fp32 accumulators of 16 m16n8 tiles (N = 8 columns of K): an
// accumulator tile and an A fragment share their layout, so the state is the A operand
// of w h^T and q h^T as it stands (rounded to fp16; the reference reads a bf16 copy),
// and so are the new values, accumulated as [v][t], for the state's update and for the
// chunk's own part of the output. A block is 4 warps (64 rows of V); what they share,
// the chunk's w, q and k in fp16 and the masked, decayed q k^T, is in shared memory and
// read with ldmatrix. Per chunk and warp: 384 MMAs over K (w h^T, q h^T, q k^T), 36 for
// the chunk's part of the output, 128 for the state. Only o and the final state are
// written: no per-chunk states (33 MiB a layer for 2048 tokens) and no v_new.
//
// 2048 tokens, 32 heads on a 2080 Ti: 0.8 ms (a third of it staging w, q and k). The
// two kernels this replaces, with the state's fp32 master in global memory and every
// product staged through shared memory with `wmma`: 1.2 + 0.8 ms; Triton's: 8 + 2.6.
//
//   STACK=qwen4 scripts/build-sm75-kernels.sh
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define K 128
#define V 128
#define BT 64
#define BV 64
#define NW 4

static __device__ __forceinline__ float from_bf16(uint16_t bits) {
  return __uint_as_float((uint32_t)bits << 16);
}
static __device__ __forceinline__ uint16_t to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static __device__ __forceinline__ uint16_t to_f16(float x) {
  return __half_as_ushort(__float2half_rn(x));
}

struct GdnFusedArgs {
  const uint16_t* q;        // bf16 (T, Hg, K)
  const uint16_t* k;        // bf16 (T, Hg, K)
  const uint16_t* w;        // bf16 (T, H, K)
  const uint16_t* u;        // bf16 (T, H, V)
  const float* g;           // fp32 (T, H) chunk-local cumulative log decay
  uint16_t* o;              // bf16 (T, H, V)
  const float* h0;          // fp32 (N, H, V, K) or null
  float* state;             // fp32 (N, H, V, K): the final state
  const int32_t* cu_seqlens;      // (N + 1) or null: one sequence of `tokens`
  float* checkpoint_state;        // fp32 (N, H, V, K) or null
  const int32_t* checkpoint_offsets;
  float scale;
  int32_t tokens, heads, key_heads, sequences;
};

#define ROW (K * 2 + 16)     // 16 bytes of padding: a fragment's 32 lanes on distinct banks
#define AROW (BT * 2 + 16)
struct alignas(16) SharedFused {
  uint8_t w[BT * ROW], q[BT * ROW], k[BT * ROW];   // fp16 rows of the chunk
  uint8_t a[BT * AROW];                            // fp16 (t, j): q k^T, decayed, j <= t
  float g[BT], decay[BT], to_last[BT];             // g, exp(g), exp(g_last - g) (0 past the end)
};

#define LDM4(r, addr) asm volatile( \
  "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
  : "=r"((r)[0]), "=r"((r)[1]), "=r"((r)[2]), "=r"((r)[3]) : "r"(addr))
#define LDM4T(r, addr) asm volatile( \
  "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" \
  : "=r"((r)[0]), "=r"((r)[1]), "=r"((r)[2]), "=r"((r)[3]) : "r"(addr))
#define LDM2(r, addr) asm volatile( \
  "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" \
  : "=r"((r)[0]), "=r"((r)[1]) : "r"(addr))

static __device__ __forceinline__ void mma32(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}
static __device__ __forceinline__ uint32_t half2_of(float lo, float hi) {
  return (uint32_t)to_f16(lo) | ((uint32_t)to_f16(hi) << 16);
}
static __device__ __forceinline__ float as_bf16(float x) { return from_bf16(to_bf16(x)); }
// Four bf16 -> four fp16.
static __device__ __forceinline__ uint64_t bf4_to_h4(uint64_t x) {
  uint64_t y = 0;
#pragma unroll
  for (int i = 0; i < 4; i++)
    y |= (uint64_t)to_f16(__uint_as_float((uint32_t)((x >> (16 * i)) & 0xFFFFu) << 16)) << (16 * i);
  return y;
}

__global__ void __launch_bounds__(NW * 32) gdn_fused_kernel(const GdnFusedArgs a) {
  extern __shared__ __align__(16) unsigned char raw_shared[];
  SharedFused& sm = *(SharedFused*)raw_shared;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, lg = lane / 4, lt = lane % 4;
  const int i_n = blockIdx.y / a.heads, i_h = blockIdx.y % a.heads;
  const int va = blockIdx.x * BV + warp * 16 + lg, vb = va + 8;   // the lane's two rows of V
  int32_t bos = 0, T = a.tokens;
  if (a.cu_seqlens) {
    bos = a.cu_seqlens[i_n];
    T = a.cu_seqlens[i_n + 1] - bos;
  } else {
    bos = i_n * a.tokens;
  }
  const int32_t chunks = (T + BT - 1) / BT;
  const int64_t H = a.heads, Hg = a.key_heads;
  const int key_head = i_h / (a.heads / a.key_heads);
  int32_t i_c = -1;
  if (a.checkpoint_state) {
    const int32_t o_c = a.checkpoint_offsets[i_n];
    if (o_c > 0 && o_c % BT == 0 && o_c < T) i_c = o_c / BT;
  }
  const int64_t row_a = ((int64_t)blockIdx.y * V + va) * K, row_b = ((int64_t)blockIdx.y * V + vb) * K;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(sm.w), sq = (uint32_t)__cvta_generic_to_shared(sm.q);
  const uint32_t sk = (uint32_t)__cvta_generic_to_shared(sm.k), sa = (uint32_t)__cvta_generic_to_shared(sm.a);

  // The state: tile s holds h[va][8s + 2lt, + 1] and h[vb][the same].
  float st[K / 8][4];
#pragma unroll
  for (int s = 0; s < K / 8; s++) {
    const int kk = 8 * s + 2 * lt;
    st[s][0] = a.h0 ? a.h0[row_a + kk] : 0.0f;
    st[s][1] = a.h0 ? a.h0[row_a + kk + 1] : 0.0f;
    st[s][2] = a.h0 ? a.h0[row_b + kk] : 0.0f;
    st[s][3] = a.h0 ? a.h0[row_b + kk + 1] : 0.0f;
  }

  for (int32_t i_t = 0; i_t < chunks; i_t++) {
    const int32_t t0 = i_t * BT;
    const int32_t valid = T - t0 < BT ? T - t0 : BT;   // tokens of this chunk
    const float g_last = a.g[((int64_t)bos + t0 + valid - 1) * H + i_h];
    if (i_t == i_c) {
#pragma unroll
      for (int s = 0; s < K / 8; s++) {
        const int kk = 8 * s + 2 * lt;
        a.checkpoint_state[row_a + kk] = st[s][0];
        a.checkpoint_state[row_a + kk + 1] = st[s][1];
        a.checkpoint_state[row_b + kk] = st[s][2];
        a.checkpoint_state[row_b + kk + 1] = st[s][3];
      }
    }
    __syncthreads();   // the last chunk's readers are done
    for (int i = tid; i < BT * (K / 4); i += NW * 32) {
      const int t = i / (K / 4), c = i % (K / 4);
      uint64_t xw = 0, xq = 0, xk = 0;
      if (t < valid) {
        xw = bf4_to_h4(*(const uint64_t*)(a.w + (((int64_t)bos + t0 + t) * H + i_h) * K + 4 * c));
        xq = bf4_to_h4(*(const uint64_t*)(a.q + (((int64_t)bos + t0 + t) * Hg + key_head) * K + 4 * c));
        xk = bf4_to_h4(*(const uint64_t*)(a.k + (((int64_t)bos + t0 + t) * Hg + key_head) * K + 4 * c));
      }
      *(uint64_t*)(sm.w + t * ROW + 8 * c) = xw;
      *(uint64_t*)(sm.q + t * ROW + 8 * c) = xq;
      *(uint64_t*)(sm.k + t * ROW + 8 * c) = xk;
    }
    if (tid < BT) {
      const float value = tid < valid ? a.g[((int64_t)bos + t0 + tid) * H + i_h] : 0.0f;
      sm.g[tid] = value;
      sm.decay[tid] = expf(value);
      sm.to_last[tid] = tid < valid ? expf(g_last - value) : 0.0f;
    }
    __syncthreads();

    // Over K: c1 = h w^T and os = h q^T as [v][t] (8 tiles of 8 tokens), and the warp's
    // 16 columns j of q k^T as [t][j] (4 tiles of 16 tokens x 2 of 8 columns).
    float c1[8][4], os[8][4], qk[4][2][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) c1[n][i] = os[n][i] = qk[n / 2][n % 2][i] = 0.0f;
#pragma unroll 1
    for (int s = 0; s < K / 8; s++) {
      uint32_t bw[8], bq[8], bk[2];
      LDM4(bw, sw + lane * ROW + s * 16);
      LDM4(bw + 4, sw + (32 + lane) * ROW + s * 16);
      LDM4(bq, sq + lane * ROW + s * 16);
      LDM4(bq + 4, sq + (32 + lane) * ROW + s * 16);
      LDM2(bk, sk + (warp * 16 + lane % 16) * ROW + s * 16);
      // The state's columns 8s.. : the switch keeps `st` in registers.
      uint32_t a0 = 0, a1 = 0;
      switch (s) {
#define STATE_CASE(S) case S: a0 = half2_of(st[S][0], st[S][1]); a1 = half2_of(st[S][2], st[S][3]); break;
        STATE_CASE(0) STATE_CASE(1) STATE_CASE(2) STATE_CASE(3) STATE_CASE(4) STATE_CASE(5)
        STATE_CASE(6) STATE_CASE(7) STATE_CASE(8) STATE_CASE(9) STATE_CASE(10) STATE_CASE(11)
        STATE_CASE(12) STATE_CASE(13) STATE_CASE(14) STATE_CASE(15)
      }
#pragma unroll
      for (int n = 0; n < 8; n++) {
        mma32(c1[n], a0, a1, bw[n]);
        mma32(os[n], a0, a1, bq[n]);
      }
#pragma unroll
      for (int m = 0; m < 4; m++) {
        mma32(qk[m][0], bq[2 * m], bq[2 * m + 1], bk[0]);
        mma32(qk[m][1], bq[2 * m], bq[2 * m + 1], bk[1]);
      }
    }

    // q k^T, decayed, zero above the diagonal, as the bf16 the reference keeps.
#pragma unroll
    for (int m = 0; m < 4; m++)
#pragma unroll
      for (int x = 0; x < 2; x++) {
        const int tj = 8 * (2 * warp + x) + 2 * lt;
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const int ti = 16 * m + lg + 8 * half;
          const float gi = sm.g[ti];
          const float lo = ti >= tj ? as_bf16(qk[m][x][2 * half] * expf(gi - sm.g[tj])) : 0.0f;
          const float hi = ti >= tj + 1 ? as_bf16(qk[m][x][2 * half + 1] * expf(gi - sm.g[tj + 1])) : 0.0f;
          *(uint32_t*)(sm.a + ti * AROW + tj * 2) = half2_of(lo, hi);
        }
      }
    // v_new = u - w h^T, as A fragments [v][t]: itself, and scaled to the chunk's end.
    uint32_t vn[8][2], vs[8][2];
#pragma unroll
    for (int n = 0; n < 8; n++) {
      const int ta = 8 * n + 2 * lt;
      float value[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int t = ta + (i & 1);
        const int64_t at = (((int64_t)bos + t0 + (t < valid ? t : valid - 1)) * H + i_h) * V + (i < 2 ? va : vb);
        value[i] = t < valid ? from_bf16(a.u[at]) - c1[n][i] : 0.0f;
      }
      const float ea = sm.to_last[ta], eb = sm.to_last[ta + 1];
      vn[n][0] = half2_of(as_bf16(value[0]), as_bf16(value[1]));
      vn[n][1] = half2_of(as_bf16(value[2]), as_bf16(value[3]));
      vs[n][0] = half2_of(as_bf16(value[0] * ea), as_bf16(value[1] * eb));
      vs[n][1] = half2_of(as_bf16(value[2] * ea), as_bf16(value[3] * eb));
      const float da = sm.decay[ta], db = sm.decay[ta + 1];
      os[n][0] *= da;
      os[n][1] *= db;
      os[n][2] *= da;
      os[n][3] *= db;
    }
    __syncthreads();

    // o = (q h^T exp(g) + tril(q k^T ..) v_new) scale: tokens 8n.. take v_new of slices <= n.
#pragma unroll
    for (int n = 0; n < 8; n++) {
      uint32_t ba[8];
      LDM4(ba, sa + (8 * n + lane % 8) * AROW + (lane / 8) * 16);
      if (n >= 4) LDM4(ba + 4, sa + (8 * n + lane % 8) * AROW + (4 + lane / 8) * 16);
#pragma unroll
      for (int s = 0; s <= n; s++) mma32(os[n], vn[s][0], vn[s][1], ba[s]);
      const int ta = 8 * n + 2 * lt;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int t = ta + (i & 1);
        if (t < valid)
          a.o[(((int64_t)bos + t0 + t) * H + i_h) * V + (i < 2 ? va : vb)] = to_bf16(os[n][i] * a.scale);
      }
    }

    // h = h exp(g_last) + v_new^T k.
    const float decay = expf(g_last);
#pragma unroll
    for (int kn = 0; kn < K / 8; kn++) {
      uint32_t bk[8];
      LDM4T(bk, sk + lane * ROW + kn * 16);
      LDM4T(bk + 4, sk + (32 + lane) * ROW + kn * 16);
#pragma unroll
      for (int i = 0; i < 4; i++) st[kn][i] *= decay;
#pragma unroll
      for (int s = 0; s < 8; s++) mma32(st[kn], vs[s][0], vs[s][1], bk[s]);
    }
  }
#pragma unroll
  for (int s = 0; s < K / 8; s++) {
    const int kk = 8 * s + 2 * lt;
    a.state[row_a + kk] = st[s][0];
    a.state[row_a + kk + 1] = st[s][1];
    a.state[row_b + kk] = st[s][2];
    a.state[row_b + kk + 1] = st[s][3];
  }
}

extern "C" {
int hi_sm75_gdn_abi() { return 3; }

// The recurrence and the outputs of every chunk: one block a head, sequence and half of V.
int hi_sm75_gdn_fused(const GdnFusedArgs* a, void* stream) {
  if (a->heads < 1 || a->key_heads < 1 || a->heads % a->key_heads || a->sequences < 1) return -1;
  static bool sized = false;
  if (!sized) {
    cudaError_t error = cudaFuncSetAttribute(gdn_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int)sizeof(SharedFused));
    if (error != cudaSuccess) return (int)error;
    sized = true;
  }
  dim3 grid(V / BV, a->sequences * a->heads);
  gdn_fused_kernel<<<grid, NW * 32, sizeof(SharedFused), (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
}


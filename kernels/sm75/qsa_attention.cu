// Turing (sm75): Qwen4's sparse paged attention (QSA) on the fp16 tensor cores.
// Triton emits no tensor-core MMA for sm75, so `_qsa_sparse_paged_gqa_splitk_kernel`
// (vllm/models/qwen4_exp/nvidia/ops/qsa.py) runs its two dots as FMAs there: 25 ms a layer
// for 1024 rows on a 2080 Ti, 44% of a prefill.
//
// Same contract as that kernel, over uint8 E4M3 caches and a uint8 E4M3 query or over
// 4-bit (nvfp4 layout) caches and a bf16 query. A warp is one query row and KV head: it
// attends the tokens of the row's selected blocks and the open group's tail
// (qsa_selected_tokens), 16 keys an iteration, with everything in registers. Its GQA group
// of 8 query heads is the N side of `mma.sync.m16n8k8`, so all of a fragment is used.
// (A first version on `wmma` kept the query, the decoded keys and the probabilities in
// shared memory, 14 KB a warp: four warps on an SM in Turing's 64 KB, and an iteration
// spent on that traffic. 1024 rows of a 4-bit cache: 14.7 ms there, 3.6 here.)
// What an iteration costs is then the decoding next to its 64 MMAs, on the SM's integer
// units: 4-bit codes go a byte at a time through a table of the 256 code pairs (the one
// thing in shared memory, 1 KB) and one fp16 multiply by the scale, which is exact
// (3.8 -> 2.9 ms at a steady clock, the same bits; FP8: 2.2).
//
// Lane (g, t) = (lane / 4, lane % 4) of the fragments:
// - S = K Q^T: keys as the M side. The lane reads dims [64t, 64t + 64) of keys g and g + 8
//   and of query head g (kept for the whole kernel); step j of 32 uses dims 64t + 2j and
//   + 1 of each, the same permutation of the 256 inputs on both operands.
// - Softmax over a head's 16 scores: heads 2t and 2t + 1 are in the lanes of that t.
// - O^T += V^T P: dims as the M side, keys as the 8 inputs of a step. The lane reads dims
//   [32g, 32g + 32) of keys 2t and 2t + 1 of each half of the iteration; fragment dt of 16
//   holds dims 32g + 2dt and + 1 for heads 2t and 2t + 1. P moves between the two layouts
//   through warp shuffles.
// E4M3 bytes become fp16 holding value * 2^-8 (exact), 4-bit codes the fp16 of magnitude
// times scale (exact: two short mantissas).
//
//   STACK=qwen4 scripts/build-sm75-kernels.sh
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define D 256
#define BN 16  // keys an iteration
#define DT 16  // output fragments
#define LOG2E 1.4426950408889634f

struct QsaArgs {
  const uint8_t* q;          // E4M3 (rows, heads, D)
  const uint8_t* k;          // E4M3, paged (blocks, page, kv heads, D)
  const uint8_t* v;
  const int32_t* indices;    // (rows, block_topk) selected block ids, -1 padded
  const int64_t* positions;  // (rows) query positions, -1: padding
  const int32_t* block_table;
  const int32_t* token_to_req;
  const uint16_t* gate;      // bf16 (rows, heads, D)
  uint16_t* out;             // bf16 (rows, heads, D)
  int64_t stride_q_row, stride_q_head;
  int64_t stride_kv_blk, stride_kv_tok, stride_kv_head;
  int64_t stride_idx_row, stride_table_req;
  int64_t stride_out_row, stride_out_head;
  int64_t stride_gate_row, stride_gate_head;
  float softmax_scale;       // 1/sqrt(D) * k scale * 2^16
  float output_scale;        // v scale * 2^8
  int32_t num_rows, num_kv_heads, group;
  int32_t block_topk, compress_ratio, page_size, table_width;
  int32_t num_cache_blocks, num_requests;
  // nvfp4: caches of 144-byte rows (128 bytes of E2M1 codes, low nibble first, then one
  // E4M3 scale per 16 values) and a bf16 query. Else E4M3 bytes everywhere.
  int32_t nvfp4;
  // Split-K (decode rows): block z takes every num_splits-th iteration and writes its
  // normalized partial (splits, rows, heads, D) and log2 LSE (splits, rows, heads), fp32,
  // for `_qsa_merge_splitk_kernel`. One split writes `out`.
  int32_t num_splits;
  float* partial_out;
  float* partial_lse;
};

// Two E4M3 bytes -> two fp16 holding value * 2^-8 (exact, subnormals included).
static __device__ __forceinline__ uint32_t decode2(uint32_t two) {
  uint32_t x = (two & 0xFFu) | ((two & 0xFF00u) << 8);
  return ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
}

// fp16 bits of s (low half) and 1.5 s (high half) for every E4M3 scale byte.
static __device__ const uint32_t NVFP4_SCALES[128] = {
    0x00000000u, 0x1A001800u, 0x1E001C00u, 0x20801E00u, 0x22002000u, 0x23802100u,
    0x24802200u, 0x25402300u, 0x26002400u, 0x26C02480u, 0x27802500u, 0x28202580u,
    0x28802600u, 0x28E02680u, 0x29402700u, 0x29A02780u, 0x2A002800u, 0x2AC02880u,
    0x2B802900u, 0x2C202980u, 0x2C802A00u, 0x2CE02A80u, 0x2D402B00u, 0x2DA02B80u,
    0x2E002C00u, 0x2EC02C80u, 0x2F802D00u, 0x30202D80u, 0x30802E00u, 0x30E02E80u,
    0x31402F00u, 0x31A02F80u, 0x32003000u, 0x32C03080u, 0x33803100u, 0x34203180u,
    0x34803200u, 0x34E03280u, 0x35403300u, 0x35A03380u, 0x36003400u, 0x36C03480u,
    0x37803500u, 0x38203580u, 0x38803600u, 0x38E03680u, 0x39403700u, 0x39A03780u,
    0x3A003800u, 0x3AC03880u, 0x3B803900u, 0x3C203980u, 0x3C803A00u, 0x3CE03A80u,
    0x3D403B00u, 0x3DA03B80u, 0x3E003C00u, 0x3EC03C80u, 0x3F803D00u, 0x40203D80u,
    0x40803E00u, 0x40E03E80u, 0x41403F00u, 0x41A03F80u, 0x42004000u, 0x42C04080u,
    0x43804100u, 0x44204180u, 0x44804200u, 0x44E04280u, 0x45404300u, 0x45A04380u,
    0x46004400u, 0x46C04480u, 0x47804500u, 0x48204580u, 0x48804600u, 0x48E04680u,
    0x49404700u, 0x49A04780u, 0x4A004800u, 0x4AC04880u, 0x4B804900u, 0x4C204980u,
    0x4C804A00u, 0x4CE04A80u, 0x4D404B00u, 0x4DA04B80u, 0x4E004C00u, 0x4EC04C80u,
    0x4F804D00u, 0x50204D80u, 0x50804E00u, 0x50E04E80u, 0x51404F00u, 0x51A04F80u,
    0x52005000u, 0x52C05080u, 0x53805100u, 0x54205180u, 0x54805200u, 0x54E05280u,
    0x55405300u, 0x55A05380u, 0x56005400u, 0x56C05480u, 0x57805500u, 0x58205580u,
    0x58805600u, 0x58E05680u, 0x59405700u, 0x59A05780u, 0x5A005800u, 0x5AC05880u,
    0x5B805900u, 0x5C205980u, 0x5C805A00u, 0x5CE05A80u, 0x5D405B00u, 0x5DA05B80u,
    0x5E005C00u, 0x5EC05C80u, 0x5F805D00u, 0x60205D80u, 0x60805E00u, 0x60E05E80u,
    0x61405F00u, 0x7F807F80u,
};

static __device__ __forceinline__ uint16_t to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float from_bf16(uint16_t bits) {
  return __uint_as_float((uint32_t)bits << 16);
}

static __device__ __forceinline__ void mma_16x8x8(float* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

// A byte of two E2M1 codes -> their two values in fp16 (low code in the low half), before
// the scale: 0, .5, 1, 1.5, 2, 3, 4, 6 and a sign.
static __device__ __forceinline__ uint32_t e2m1_pair(uint32_t byte) {
  const uint64_t low = 0x3E003C0038000000ull, high = 0x4600440042004000ull;
  uint32_t out = 0;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t code = (byte >> (4 * i)) & 15u;
    out |= ((uint32_t)(((code & 4u ? high : low) >> (16 * (code & 3u))) & 0xFFFFu) | ((code & 8u) << 12)) << (16 * i);
  }
  return out;
}
// The fp16 of an E4M3 scale byte, twice.
static __device__ __forceinline__ uint32_t scale2(uint32_t scale_byte) {
  return (NVFP4_SCALES[scale_byte & 0x7Fu] & 0xFFFFu) * 0x10001u;
}
// Two unscaled values times their scale: exact (five significant bits at most).
static __device__ __forceinline__ uint32_t scaled2(uint32_t pair, uint32_t scale) {
  const __half2 product = __hmul2(*reinterpret_cast<const __half2*>(&pair), *reinterpret_cast<const __half2*>(&scale));
  return *reinterpret_cast<const uint32_t*>(&product);
}

static __device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  return (uint32_t)__half_as_ushort(__float2half_rn(lo)) |
         ((uint32_t)__half_as_ushort(__float2half_rn(hi)) << 16);
}

template <bool NVFP4>
__global__ void __launch_bounds__(32) qsa_sparse_kernel(const QsaArgs a) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int row = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
  const int first_head = kv_head * a.group;
  // 4-bit codes decode through a table of the 256 bytes: the only shared memory (1 KB).
  __shared__ uint32_t pairs[NVFP4 ? 256 : 1];
  if (NVFP4) {
    for (int i = lane; i < 256; i += 32) pairs[i] = e2m1_pair(i);
    __syncwarp();
  }

  const int32_t request = a.token_to_req[row];
  const int64_t position = a.positions[row];
  const int32_t seq_len = position + 1 > 0 ? (int32_t)(position + 1) : 0;
  const int32_t visible = seq_len / a.compress_ratio;
  const int32_t expanded = (visible < a.block_topk ? visible : a.block_topk) * a.compress_ratio;
  const int32_t tail_start = visible * a.compress_ratio;
  const bool live = request >= 0 && request < a.num_requests;
  const int32_t count = live ? expanded + (seq_len - tail_start) : 0;
  const int64_t head_offset = (int64_t)kv_head * a.stride_kv_head;

  // Query head g, dims [64t, 64t + 64), as 32 fp16 pairs (zero past the group).
  uint32_t q[32];
  {
    const uint8_t* at = a.q + (int64_t)row * a.stride_q_row +
                        (int64_t)(first_head + min(g, a.group - 1)) * a.stride_q_head;
    if (NVFP4) {  // bf16
      const uint32_t* src = (const uint32_t*)at + 32 * t;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const uint32_t v = src[j];
        q[j] = pack_half2(from_bf16((uint16_t)v), from_bf16((uint16_t)(v >> 16)));
      }
    } else {
      const uint16_t* src = (const uint16_t*)at + 32 * t;
#pragma unroll
      for (int j = 0; j < 32; j++) q[j] = decode2(src[j]);
    }
    if (g >= a.group) {
#pragma unroll
      for (int j = 0; j < 32; j++) q[j] = 0;
    }
  }
  float o[DT][4];
#pragma unroll
  for (int dt = 0; dt < DT; dt++) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float m[2] = {-1.0e20f, -1.0e20f}, l[2] = {0.0f, 0.0f};  // heads 2t and 2t + 1
  const float score_scale = a.softmax_scale * LOG2E;

  for (int c0 = split * BN; c0 < count; c0 += a.num_splits * BN) {
    // Cache rows of keys g and g + 8 (-1: none), then those of this lane's V keys from
    // the lanes that resolved them.
    int64_t slot[2];  // byte offsets
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int32_t c = c0 + g + 8 * h;
      slot[h] = -1;
      if (c < count) {
        int32_t token;
        if (c < expanded) {
          const int32_t block = a.indices[(int64_t)row * a.stride_idx_row + c / a.compress_ratio];
          token = block >= 0 ? block * a.compress_ratio + c % a.compress_ratio : -1;
        } else {
          token = tail_start + (c - expanded);
        }
        if (token >= 0 && token / a.page_size < a.table_width) {
          const int32_t physical =
              a.block_table[(int64_t)request * a.stride_table_req + token / a.page_size];
          if (physical >= 0 && physical < a.num_cache_blocks)
            slot[h] = (int64_t)physical * a.stride_kv_blk +
                      (int64_t)(token % a.page_size) * a.stride_kv_tok + head_offset;
        }
      }
    }
    int64_t vslot[2][2];  // [half of the iteration][key 2t, 2t + 1]
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t lo = __shfl_sync(0xFFFFFFFFu, (uint32_t)slot[h], 8 * t + 4 * i);
        const uint32_t hi = __shfl_sync(0xFFFFFFFFu, (uint32_t)(slot[h] >> 32), 8 * t + 4 * i);
        vslot[h][i] = (int64_t)(((uint64_t)hi << 32) | lo);
      }
    }

    // Every read of the iteration before the products.
    uint32_t kraw[2][16], kscale[2] = {0, 0};
    uint32_t vraw[2][2][8], vscale[2][2] = {{0, 0}, {0, 0}};
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint4 w[4] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0),
                    make_uint4(0, 0, 0, 0)};
      if (slot[h] >= 0) {
        const uint8_t* key = a.k + slot[h];
        if (NVFP4) {
          const uint4* src = (const uint4*)(key + 32 * t);
          w[0] = __ldg(src), w[1] = __ldg(src + 1);
          kscale[h] = __ldg((const uint32_t*)(key + D / 2 + 4 * t));
        } else {
          const uint4* src = (const uint4*)(key + 64 * t);
          w[0] = __ldg(src), w[1] = __ldg(src + 1), w[2] = __ldg(src + 2), w[3] = __ldg(src + 3);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
        kraw[h][4 * i] = w[i].x, kraw[h][4 * i + 1] = w[i].y, kraw[h][4 * i + 2] = w[i].z,
        kraw[h][4 * i + 3] = w[i].w;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        uint4 v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
        if (vslot[h][i] >= 0) {
          const uint8_t* key = a.v + vslot[h][i];
          if (NVFP4) {
            v[0] = __ldg((const uint4*)(key + 16 * g));
            vscale[h][i] = __ldg((const uint16_t*)(key + D / 2 + 2 * g));
          } else {
            const uint4* src = (const uint4*)(key + 32 * g);
            v[0] = __ldg(src), v[1] = __ldg(src + 1);
          }
        }
        vraw[h][i][0] = v[0].x, vraw[h][i][1] = v[0].y, vraw[h][i][2] = v[0].z,
        vraw[h][i][3] = v[0].w, vraw[h][i][4] = v[1].x, vraw[h][i][5] = v[1].y,
        vraw[h][i][6] = v[1].z, vraw[h][i][7] = v[1].w;
      }
    }

    // S[key][head] = K Q^T: s0, s1 key g, heads 2t and 2t + 1; s2, s3 key g + 8.
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (NVFP4) {
#pragma unroll
      for (int group16 = 0; group16 < 4; group16++) {
        const uint32_t sa = scale2(kscale[0] >> (8 * group16)), sb = scale2(kscale[1] >> (8 * group16));
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int j = 8 * group16 + i;
          const uint32_t ba = (kraw[0][j >> 2] >> (8 * (j & 3))) & 0xFFu;
          const uint32_t bb = (kraw[1][j >> 2] >> (8 * (j & 3))) & 0xFFu;
          mma_16x8x8(s, scaled2(pairs[ba], sa), scaled2(pairs[bb], sb), q[j]);
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 32; j++) {
        const uint32_t pa = (kraw[0][j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
        const uint32_t pb = (kraw[1][j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
        mma_16x8x8(s, decode2(pa), decode2(pb), q[j]);
      }
    }

    // Online softmax of heads 2t and 2t + 1 over the 16 keys (the lanes of this t).
    const bool valid[2] = {slot[0] >= 0, slot[1] >= 0};
    float best[2], alpha[2], sum[2] = {0.0f, 0.0f}, p[4];
#pragma unroll
    for (int e = 0; e < 4; e++) s[e] = valid[e >> 1] ? s[e] * score_scale : -1.0e20f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      best[i] = fmaxf(m[i], fmaxf(s[i], s[2 + i]));
      best[i] = fmaxf(best[i], __shfl_xor_sync(0xFFFFFFFFu, best[i], 4));
      best[i] = fmaxf(best[i], __shfl_xor_sync(0xFFFFFFFFu, best[i], 8));
      best[i] = fmaxf(best[i], __shfl_xor_sync(0xFFFFFFFFu, best[i], 16));
      alpha[i] = exp2f(m[i] - best[i]);
      p[i] = valid[0] ? exp2f(s[i] - best[i]) : 0.0f;
      p[2 + i] = valid[1] ? exp2f(s[2 + i] - best[i]) : 0.0f;
      sum[i] = p[i] + p[2 + i];
      sum[i] += __shfl_xor_sync(0xFFFFFFFFu, sum[i], 4);
      sum[i] += __shfl_xor_sync(0xFFFFFFFFu, sum[i], 8);
      sum[i] += __shfl_xor_sync(0xFFFFFFFFu, sum[i], 16);
      l[i] = l[i] * alpha[i] + sum[i];
      m[i] = best[i];
    }
    // P[key][head] as the B operand of each half: keys 2t and 2t + 1 for head g, which the
    // lanes (2t, g / 2) and (2t + 1, g / 2) hold in the register of g's parity.
    uint32_t pb[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int from = 8 * t + (g >> 1);
      const float a0 = __shfl_sync(0xFFFFFFFFu, p[2 * h], from);
      const float a1 = __shfl_sync(0xFFFFFFFFu, p[2 * h + 1], from);
      const float b0 = __shfl_sync(0xFFFFFFFFu, p[2 * h], from + 4);
      const float b1 = __shfl_sync(0xFFFFFFFFu, p[2 * h + 1], from + 4);
      pb[h] = pack_half2(g & 1 ? a1 : a0, g & 1 ? b1 : b0);
    }

    // O^T = O^T alpha + V^T P.
    const bool rescale = alpha[0] < 1.0f || alpha[1] < 1.0f;
#pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      if (rescale) o[dt][0] *= alpha[0], o[dt][1] *= alpha[1], o[dt][2] *= alpha[0], o[dt][3] *= alpha[1];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a0, a1;
        if (NVFP4) {
          const uint32_t ba = (vraw[h][0][dt >> 2] >> (8 * (dt & 3))) & 0xFFu;
          const uint32_t bb = (vraw[h][1][dt >> 2] >> (8 * (dt & 3))) & 0xFFu;
          const uint32_t xa = scaled2(pairs[ba], scale2(vscale[h][0] >> (8 * (dt >> 3))));
          const uint32_t xb = scaled2(pairs[bb], scale2(vscale[h][1] >> (8 * (dt >> 3))));
          a0 = (xa & 0xFFFFu) | (xb << 16);
          a1 = (xa >> 16) | (xb & 0xFFFF0000u);
        } else {
          const uint32_t wa = (vraw[h][0][dt >> 1] >> (16 * (dt & 1))) & 0xFFFFu;
          const uint32_t wb = (vraw[h][1][dt >> 1] >> (16 * (dt & 1))) & 0xFFFFu;
          a0 = decode2((wa & 0xFFu) | ((wb & 0xFFu) << 8));
          a1 = decode2((wa >> 8) | (wb & 0xFF00u));
        }
        mma_16x8x8(o[dt], a0, a1, pb[h]);
      }
    }
  }

  // Heads 2t and 2t + 1, dims [32g, 32g + 32): o[dt][i] is dim 32g + 2dt of head 2t + i,
  // o[dt][2 + i] dim 32g + 2dt + 1. out = bf16(O / l * output_scale) * sigmoid(gate).
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int head = 2 * t + i;
    if (head >= a.group) continue;
    const float inv = l[i] > 0.0f ? a.output_scale / fmaxf(l[i], 1.0e-20f) : 0.0f;
    if (a.num_splits > 1) {
      const int64_t part =
          ((int64_t)split * a.num_rows + row) * (a.num_kv_heads * a.group) + first_head + head;
      float* dst = a.partial_out + part * D + 32 * g;
#pragma unroll
      for (int dt = 0; dt < DT; dt++) dst[2 * dt] = o[dt][i] * inv, dst[2 * dt + 1] = o[dt][2 + i] * inv;
      if (g == 0)
        a.partial_lse[part] = l[i] > 0.0f ? m[i] + log2f(fmaxf(l[i], 1.0e-20f)) : -INFINITY;
      continue;
    }
    const uint16_t* gate = a.gate + (int64_t)row * a.stride_gate_row +
                           (int64_t)(first_head + head) * a.stride_gate_head + 32 * g;
    uint16_t* dst = a.out + (int64_t)row * a.stride_out_row +
                    (int64_t)(first_head + head) * a.stride_out_head + 32 * g;
#pragma unroll
    for (int dt = 0; dt < DT; dt++) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const float value = from_bf16(to_bf16(o[dt][2 * e + i] * inv));
        dst[2 * dt + e] = to_bf16(value / (1.0f + expf(-from_bf16(gate[2 * dt + e]))));
      }
    }
  }
}

// The index's scores of a few decode rows: logits[row][column] = sum over the four index
// heads of relu(q[row][head] . key[column]), keys read from the paged bf16 cache of
// compressed keys as they are. A CUDA graph fixes the columns at the longest context, so
// the fp16 product on cuBLAS gathered and cast every key of the table at every step and
// layer (8 kernels over 11 MB at 170k tokens).
//
// One warp takes 16 columns, with no shared memory (64 KB an SM would hold 7 such warps):
// `mma.sync.m16n8k8` with the keys as the A operand and 8 query vectors (2 rows) as the
// N side. Lane (g, t) of the fragments (g = lane / 4, t = lane % 4) reads 64 contiguous
// bytes of keys g and g + 8 and of query vector g; step j of the 16 uses its pair j of
// each: the same permutation of the 128 inputs on both operands. bf16 becomes fp16 as it
// is read (exact within fp16's range).
#define ID 128
struct QsaIndexArgs {
  const uint16_t* q;          // bf16 (rows, 4, 128)
  const uint16_t* k;          // bf16 (blocks, page_size, 1, 128), 16-byte aligned rows
  const int32_t* page_table;  // (pages) of the request; negative: none
  float* logits;              // (rows, columns)
  int64_t stride_q_row, stride_q_head, stride_k_blk, stride_k_tok, stride_logits_row;
  int32_t num_rows, num_heads, page_size, num_pages, num_cache_blocks, columns;
  // (rows) the columns each row's top-k reads; null: all. A CUDA graph sizes `columns`
  // for the longest context: the tiles past every row's count are skipped.
  const int32_t* visible;
};

// Two bf16 -> two fp16, rounded to nearest even.
static __device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
  const __half lo = __float2half_rn(__uint_as_float(v << 16));
  const __half hi = __float2half_rn(__uint_as_float(v & 0xffff0000u));
  return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

// The 16 columns from c0, every row.
static __device__ __forceinline__ void index_scores_tile(const QsaIndexArgs& a, int c0) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  uint32_t ka[16], kb[16];
#pragma unroll
  for (int half = 0; half < 2; half++) {
    const int c = c0 + g + 8 * half, page = c / a.page_size;
    const int block = c < a.columns && page < a.num_pages ? a.page_table[page] : -1;
    uint32_t* words = half ? kb : ka;
    if (block >= 0 && block < a.num_cache_blocks) {
      const uint4* key = (const uint4*)(a.k + (int64_t)block * a.stride_k_blk +
                                        (int64_t)(c % a.page_size) * a.stride_k_tok + t * 32);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const uint4 w = __ldg(key + i);
        words[4 * i] = bf2_to_h2(w.x), words[4 * i + 1] = bf2_to_h2(w.y);
        words[4 * i + 2] = bf2_to_h2(w.z), words[4 * i + 3] = bf2_to_h2(w.w);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; i++) words[i] = 0;
    }
  }
  // 8 query vectors a pass: 2 rows of 4 heads; lanes t = 0, 1 hold row 0's, 2, 3 row 1's.
  for (int r0 = 0; r0 < a.num_rows; r0 += 2) {
    const int row = r0 + (g >> 2), head = g & 3;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    // A past-the-end row reads the last one's vector: its sums are not stored. The
    // warp runs every mma together (no branch around a `.sync` instruction).
    const uint32_t* q = (const uint32_t*)(
        a.q + (int64_t)min(row, a.num_rows - 1) * a.stride_q_row +
        (int64_t)head * a.stride_q_head + t * 32);
#pragma unroll
    for (int j = 0; j < 16; j++) mma_16x8x8(c, ka[j], kb[j], bf2_to_h2(__ldg(q + j)));
    // c0, c1: key g, vectors 2t, 2t + 1; c2, c3: key g + 8. A row's four heads are in
    // the lanes t and t ^ 1.
    float lo = fmaxf(c[0], 0.f) + fmaxf(c[1], 0.f), hi = fmaxf(c[2], 0.f) + fmaxf(c[3], 0.f);
    lo += __shfl_xor_sync(0xffffffffu, lo, 1);
    hi += __shfl_xor_sync(0xffffffffu, hi, 1);
    const int out_row = r0 + (t >> 1);
    if ((t & 1) == 0 && out_row < a.num_rows) {
      float* out = a.logits + (int64_t)out_row * a.stride_logits_row + c0 + g;
      if (c0 + g < a.columns) out[0] = lo;
      if (c0 + g + 8 < a.columns) out[8] = hi;
    }
  }
}

__global__ void qsa_index_scores_kernel(const QsaIndexArgs a) {
  int limit = a.columns;  // the same in every lane: the loop stays warp-uniform
  if (a.visible) {
    int most = 0;
    for (int r = 0; r < a.num_rows; r++) most = max(most, __ldg(a.visible + r));
    limit = min(limit, most);
  }
  for (int c0 = blockIdx.x * 16; c0 < limit; c0 += gridDim.x * 16) index_scores_tile(a, c0);
}

// One wave of one-warp blocks (16 an SM): with `visible` most of a decode graph's
// columns are past the context, and a block of them costs its launch only.
static int index_scores_grid(int tiles) {
  static int sms = 0;
  if (!sms) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  }
  return tiles < 16 * sms ? tiles : 16 * sms;
}

extern "C" {
int hi_sm75_qsa_abi() { return 4; }

// 0 or a CUDA error. One warp a row, KV head and split; cache rows 16-byte aligned.
int hi_sm75_qsa_sparse(const QsaArgs* a, void* stream) {
  if (a->group < 1 || a->group > 8 || a->num_rows < 1 || a->num_splits < 1) return -1;
  dim3 grid(a->num_rows, a->num_kv_heads, a->num_splits);
  if (a->nvfp4)
    qsa_sparse_kernel<true><<<grid, 32, 0, (cudaStream_t)stream>>>(*a);
  else
    qsa_sparse_kernel<false><<<grid, 32, 0, (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}

// 0 or a CUDA error. Up to 16 rows of one request.
int hi_sm75_qsa_index_scores(const QsaIndexArgs* a, void* stream) {
  if (a->num_rows < 1 || a->num_rows > 16 || a->num_heads != 4 || a->columns < 1) return -1;
  qsa_index_scores_kernel<<<index_scores_grid((a->columns + 15) / 16), 32, 0,
                            (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
}

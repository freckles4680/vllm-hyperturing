// Turing (sm75): Qwen4's sparse paged attention (QSA) on the fp16 tensor cores.
// Triton emits no tensor-core MMA for sm75, so `_qsa_sparse_paged_gqa_splitk_kernel`
// (vllm/models/qwen4_exp/nvidia/ops/qsa.py) runs its two dots as FMAs there: 25 ms a layer
// for 1024 rows on a 2080 Ti, 44% of a prefill.
//
// Same contract as that kernel with one split, over uint8 E4M3 caches and a uint8 E4M3
// query: a block is one query row and KV head, its GQA group (8 heads) in the first rows
// of 16x16x16 fragments. A row attends the tokens of its selected blocks and the open
// group's tail (qsa_selected_tokens), 16 keys an iteration: the warp reads a key's 256
// bytes as 64 words (lane l takes words l and l + 32), decodes them to fp16 in shared
// memory (value * 2^-8, exact), and keeps the output accumulators in fragments. When a
// row's running maximum moves, the accumulators pass through shared memory to be rescaled.
//
//   STACK=qwen4 scripts/build-sm75-kernels.sh
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
using namespace nvcuda;

#define D 256
#define DT (D / 16)
#define BN 16
#define ROWS 16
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

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> FragBc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> FragBr;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;

struct alignas(32) Shared {
  uint16_t q[8 * D];       // fp16 bits: the group's query rows (8 at most here); a fragment's
                           // rows past them read into `kv`: their results are never used
  uint16_t kv[BN * D];     // fp16 bits: K of the iteration, then V
  float s[ROWS * BN];      // scores; then a scratch accumulator tile
  uint16_t p[ROWS * BN];   // fp16 probabilities relative to the running maximum
  int64_t offset[BN];      // cache byte offset of each key, -1: none
  float m[ROWS], l[ROWS], alpha[ROWS];
  int32_t rescale;
};

// Two E4M3 bytes -> two fp16 holding value * 2^-8 (exact, subnormals included).
static __device__ __forceinline__ uint32_t decode2(uint32_t two) {
  uint32_t x = (two & 0xFFu) | ((two & 0xFF00u) << 8);
  return ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
}

static __device__ __forceinline__ void store_decoded(uint16_t* row, int word, uint32_t raw) {
  uint32_t* out = (uint32_t*)row + 2 * word;
  out[0] = decode2(raw & 0xFFFFu);
  out[1] = decode2(raw >> 16);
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

// A word of E2M1 codes (8 values) times their group's scale -> 8 fp16 (exact: two short
// mantissas). `scale_byte` is E4M3.
static __device__ __forceinline__ void store_nvfp4(uint16_t* row, int word, uint32_t raw,
                                                   uint32_t scale_byte) {
  // The eight magnitudes times the scale, as fp16 in two registers: s and 1.5 s, and
  // their halves and doubles by exponent (the scale is at least 2^-9: all normal).
  const uint32_t entry = NVFP4_SCALES[scale_byte & 0x7Fu];
  const uint64_t one = entry & 0xFFFFu, three_halves = entry >> 16;
  const uint64_t low = ((one - 0x400u) << 16) | (one << 32) | (three_halves << 48);   // 0, .5, 1, 1.5
  const uint64_t high = (one + 0x400u) | ((three_halves + 0x400u) << 16) | ((one + 0x800u) << 32) |
                        ((three_halves + 0x800u) << 48);                              // 2, 3, 4, 6
  uint16_t* out = row + 8 * word;
  for (int i = 0; i < 8; i++) {
    const uint32_t code = (raw >> (4 * i)) & 0xFu;
    const uint64_t table = code & 4u ? high : low;
    out[i] = (uint16_t)((table >> (16 * (code & 3u))) & 0xFFFFu) | (uint16_t)((code & 8u) << 12);
  }
}

static __device__ __forceinline__ uint16_t to_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float from_bf16(uint16_t bits) {
  return __uint_as_float((uint32_t)bits << 16);
}

template <bool NVFP4>
__global__ void qsa_sparse_kernel(const QsaArgs a) {
  extern __shared__ __align__(32) unsigned char raw_shared[];
  Shared& sm = *(Shared*)raw_shared;
  const int lane = threadIdx.x;
  const int row = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
  const int first_head = kv_head * a.group;

  const int32_t request = a.token_to_req[row];
  const int64_t position = a.positions[row];
  const int32_t seq_len = position + 1 > 0 ? (int32_t)(position + 1) : 0;
  const int32_t visible = seq_len / a.compress_ratio;
  const int32_t expanded = (visible < a.block_topk ? visible : a.block_topk) * a.compress_ratio;
  const int32_t tail_start = visible * a.compress_ratio;
  const bool live = request >= 0 && request < a.num_requests;
  const int32_t count = live ? expanded + (seq_len - tail_start) : 0;

  // The group's query rows, decoded; rows past the group are zero.
  for (int r = 0; r < a.group; r++) {
    const uint8_t* at = a.q + (int64_t)row * a.stride_q_row + (int64_t)(first_head + r) * a.stride_q_head;
    if (NVFP4) {  // a bf16 query
      const uint16_t* src = (const uint16_t*)at;
      for (int d = lane; d < D; d += 32)
        sm.q[r * D + d] = __half_as_ushort(__float2half_rn(from_bf16(src[d])));
    } else {
      const uint32_t* src = (const uint32_t*)at;
      store_decoded(sm.q + r * D, lane, src[lane]);
      store_decoded(sm.q + r * D, lane + 32, src[lane + 32]);
    }
  }
  if (lane < ROWS) {
    sm.m[lane] = -1.0e20f;
    sm.l[lane] = 0.0f;
  }
  FragC acc[DT];
  for (int dt = 0; dt < DT; dt++) wmma::fill_fragment(acc[dt], 0.0f);
  __syncwarp();
  FragA qfrag[DT];
  for (int dt = 0; dt < DT; dt++) wmma::load_matrix_sync(qfrag[dt], (const __half*)(sm.q + dt * 16), D);

  const float score_scale = a.softmax_scale * LOG2E;
  for (int c0 = split * BN; c0 < count; c0 += a.num_splits * BN) {
    // Lane j resolves key j of the iteration.
    if (lane < BN) {
      const int32_t c = c0 + lane;
      int64_t offset = -1;
      if (c < count) {
        int32_t token;
        if (c < expanded) {
          const int32_t block = a.indices[(int64_t)row * a.stride_idx_row + c / a.compress_ratio];
          token = block >= 0 ? block * a.compress_ratio + c % a.compress_ratio : -1;
        } else {
          token = tail_start + (c - expanded);
        }
        if (token >= 0) {
          const int32_t page = token / a.page_size;
          if (page < a.table_width) {
            const int32_t physical = a.block_table[(int64_t)request * a.stride_table_req + page];
            if (physical >= 0 && physical < a.num_cache_blocks)
              offset = (int64_t)physical * a.stride_kv_blk +
                       (int64_t)(token % a.page_size) * a.stride_kv_tok +
                       (int64_t)kv_head * a.stride_kv_head;
          }
        }
      }
      sm.offset[lane] = offset;
    }
    __syncwarp();

    // K and V bytes of the 16 keys: every read before the first store.
    // E4M3: two words a lane. nvfp4: a word of codes and its group's scale byte.
    uint32_t kraw[2 * BN], vraw[2 * BN];
    for (int j = 0; j < BN; j++) {
      const int64_t offset = sm.offset[j];
      kraw[2 * j] = kraw[2 * j + 1] = vraw[2 * j] = vraw[2 * j + 1] = 0;
      if (offset >= 0) {
        const uint32_t* ks = (const uint32_t*)(a.k + offset);
        const uint32_t* vs = (const uint32_t*)(a.v + offset);
        kraw[2 * j] = ks[lane];
        vraw[2 * j] = vs[lane];
        if (NVFP4) {
          kraw[2 * j + 1] = a.k[offset + D / 2 + lane / 2];
          vraw[2 * j + 1] = a.v[offset + D / 2 + lane / 2];
        } else {
          kraw[2 * j + 1] = ks[lane + 32];
          vraw[2 * j + 1] = vs[lane + 32];
        }
      }
    }
    for (int j = 0; j < BN; j++) {
      if (NVFP4) {
        store_nvfp4(sm.kv + j * D, lane, kraw[2 * j], kraw[2 * j + 1]);
      } else {
        store_decoded(sm.kv + j * D, lane, kraw[2 * j]);
        store_decoded(sm.kv + j * D, lane + 32, kraw[2 * j + 1]);
      }
    }
    __syncwarp();

    // Scores: Q K^T.
    FragC scores;
    wmma::fill_fragment(scores, 0.0f);
    for (int dt = 0; dt < DT; dt++) {
      FragBc kb;
      wmma::load_matrix_sync(kb, (const __half*)(sm.kv + dt * 16), D);
      wmma::mma_sync(scores, qfrag[dt], kb, scores);
    }
    wmma::store_matrix_sync(sm.s, scores, BN, wmma::mem_row_major);
    // V over K, now that the scores are out of the keys.
    for (int j = 0; j < BN; j++) {
      if (NVFP4) {
        store_nvfp4(sm.kv + j * D, lane, vraw[2 * j], vraw[2 * j + 1]);
      } else {
        store_decoded(sm.kv + j * D, lane, vraw[2 * j]);
        store_decoded(sm.kv + j * D, lane + 32, vraw[2 * j + 1]);
      }
    }
    __syncwarp();

    // Online softmax, a lane a row.
    if (lane < ROWS) {
      float best = sm.m[lane];
      float scaled[BN];
      for (int j = 0; j < BN; j++) {
        scaled[j] = sm.offset[j] >= 0 ? sm.s[lane * BN + j] * score_scale : -1.0e20f;
        best = fmaxf(best, scaled[j]);
      }
      const float alpha = exp2f(sm.m[lane] - best);
      float sum = 0.0f;
      for (int j = 0; j < BN; j++) {
        const float p = sm.offset[j] >= 0 ? exp2f(scaled[j] - best) : 0.0f;
        sum += p;
        sm.p[lane * BN + j] = __half_as_ushort(__float2half_rn(p));
      }
      sm.alpha[lane] = alpha;
      sm.l[lane] = sm.l[lane] * alpha + sum;
      sm.m[lane] = best;
    }
    if (lane == 0) sm.rescale = 0;
    __syncwarp();
    if (lane < a.group && sm.alpha[lane] < 1.0f) sm.rescale = 1;
    __syncwarp();

    if (sm.rescale) {
      for (int dt = 0; dt < DT; dt++) {
        wmma::store_matrix_sync(sm.s, acc[dt], 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < ROWS * 16; i += 32) sm.s[i] *= sm.alpha[i / 16];
        __syncwarp();
        wmma::load_matrix_sync(acc[dt], sm.s, 16, wmma::mem_row_major);
        __syncwarp();
      }
    }

    // Output: P V.
    FragA pa;
    wmma::load_matrix_sync(pa, (const __half*)sm.p, BN);
    for (int dt = 0; dt < DT; dt++) {
      FragBr vb;
      wmma::load_matrix_sync(vb, (const __half*)(sm.kv + dt * 16), D);
      wmma::mma_sync(acc[dt], pa, vb, acc[dt]);
    }
    __syncwarp();
  }

  // out = bf16(acc / l * output_scale), then times sigmoid(gate), as the Triton kernel.
  for (int dt = 0; dt < DT; dt++) {
    wmma::store_matrix_sync(sm.s, acc[dt], 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < a.group * 16; i += 32) {
      const int r = i / 16, d = dt * 16 + i % 16;
      const float l = sm.l[r];
      float value = l > 0.0f ? sm.s[i] * (a.output_scale / fmaxf(l, 1.0e-20f)) : 0.0f;
      if (a.num_splits > 1) {
        const int64_t part = ((int64_t)split * a.num_rows + row) * (a.num_kv_heads * a.group) + first_head + r;
        a.partial_out[part * D + d] = value;
        if (dt == 0 && i % 16 == 0)
          a.partial_lse[part] = l > 0.0f ? sm.m[r] + log2f(fmaxf(l, 1.0e-20f)) : -INFINITY;
        continue;
      }
      value = from_bf16(to_bf16(value));
      const float gate = from_bf16(
          a.gate[(int64_t)row * a.stride_gate_row + (int64_t)(first_head + r) * a.stride_gate_head + d]);
      value *= 1.0f / (1.0f + expf(-gate));
      a.out[(int64_t)row * a.stride_out_row + (int64_t)(first_head + r) * a.stride_out_head + d] =
          to_bf16(value);
    }
    __syncwarp();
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
};

// Two bf16 -> two fp16, rounded to nearest even.
static __device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
  const __half lo = __float2half_rn(__uint_as_float(v << 16));
  const __half hi = __float2half_rn(__uint_as_float(v & 0xffff0000u));
  return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

static __device__ __forceinline__ void mma_m16n8k8(float* c, uint32_t a0, uint32_t a1,
                                                   uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

__global__ void qsa_index_scores_kernel(const QsaIndexArgs a) {
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3, c0 = blockIdx.x * 16;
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
    for (int j = 0; j < 16; j++) mma_m16n8k8(c, ka[j], kb[j], bf2_to_h2(__ldg(q + j)));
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

extern "C" {
int hi_sm75_qsa_abi() { return 2; }

// 0 or a CUDA error. Up to 16 rows of one request.
int hi_sm75_qsa_index_scores(const QsaIndexArgs* a, void* stream) {
  if (a->num_rows < 1 || a->num_rows > 16 || a->num_heads != 4 || a->columns < 1) return -1;
  qsa_index_scores_kernel<<<(a->columns + 15) / 16, 32, 0, (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}

// 0 or a CUDA error. One block a row and KV head.
int hi_sm75_qsa_sparse(const QsaArgs* a, void* stream) {
  if (a->group < 1 || a->group > 8 || a->num_rows < 1) return -1;
  if (a->num_splits < 1) return -1;
  dim3 grid(a->num_rows, a->num_kv_heads, a->num_splits);
  if (a->nvfp4)
    qsa_sparse_kernel<true><<<grid, 32, sizeof(Shared), (cudaStream_t)stream>>>(*a);
  else
    qsa_sparse_kernel<false><<<grid, 32, sizeof(Shared), (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
}

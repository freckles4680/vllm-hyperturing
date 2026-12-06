// Turing (sm75): the chunk-state recurrence of the gated delta rule (Qwen's linear
// attention) on the fp16 tensor cores. flash-linear-attention's Triton kernel
// (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`) runs its dots as FMAs there and its
// chunks one after the other: 4 ms a layer for 1024 tokens on a 2080 Ti, with 32 blocks busy.
//
// Same contract for K = V = 128, chunks of 64, g without gk, natural exp. A block owns
// one head of one sequence and half of V (64 rows of the state). Per chunk:
//   v_new = u - w h^T                    (saved, then scaled by exp(g_last - g))
//   h     = h exp(g_last) + v_new^T k
// The state's fp32 master stays in global memory (`state`, the final state at the end);
// the products read an fp16 copy in shared memory (the Triton kernel reads a bf16 one).
//
//   STACK=qwen4 scripts/build-sm75-kernels.sh
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>
using namespace nvcuda;

#define K 128
#define V 128
#define BT 64
#define BV 64
#define NW 4

struct GdnArgs {
  const uint16_t* k;        // bf16 (T, Hg, K)
  const uint16_t* w;        // bf16 (T, H, K)
  const uint16_t* u;        // bf16 (T, H, V)
  const float* g;           // fp32 (T, H) chunk-local cumulative log decay
  uint16_t* h;              // bf16 (chunks, H, V, K): the state entering each chunk
  uint16_t* v_new;          // bf16 (T, H, V)
  const float* h0;          // fp32 (N, H, V, K) or null
  float* state;             // fp32 (N, H, V, K): master, final state on return
  const int32_t* cu_seqlens;      // (N + 1) or null: one sequence of `tokens`
  const int32_t* chunk_offsets;   // (N) with cu_seqlens
  float* checkpoint_state;        // fp32 (N, H, V, K) or null
  const int32_t* checkpoint_offsets;
  int32_t tokens, heads, key_heads, sequences;
};

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> FragBc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> FragBr;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FragC;

struct alignas(32) Shared {
  uint16_t a[BT * K];       // fp16: w of the chunk, then k
  uint16_t h[BV * K];       // fp16: the state's rows of this block
  uint16_t vt[BV * BT];     // fp16: scaled v_new, transposed (v, t)
  float tile[NW][256];
};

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

__global__ void gdn_chunk_h_kernel(const GdnArgs a) {
  extern __shared__ __align__(32) unsigned char raw_shared[];
  Shared& sm = *(Shared*)raw_shared;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int v0 = blockIdx.x * BV;
  const int i_n = blockIdx.y / a.heads, i_h = blockIdx.y % a.heads;
  int32_t bos = 0, T = a.tokens, boh = 0;
  if (a.cu_seqlens) {
    bos = a.cu_seqlens[i_n];
    T = a.cu_seqlens[i_n + 1] - bos;
    boh = a.chunk_offsets[i_n];
  } else {
    bos = i_n * a.tokens;
    boh = i_n * ((a.tokens + BT - 1) / BT);
  }
  const int32_t chunks = (T + BT - 1) / BT;
  const int64_t H = a.heads;
  const int key_head = i_h / (a.heads / a.key_heads);
  float* master = a.state + ((int64_t)blockIdx.y * V + v0) * K;
  int32_t i_c = -1;
  if (a.checkpoint_state) {
    const int32_t o_c = a.checkpoint_offsets[i_n];
    if (o_c > 0 && o_c % BT == 0 && o_c < T) i_c = o_c / BT;
  }

  for (int i = tid; i < BV * K; i += NW * 32)
    master[i] = a.h0 ? a.h0[((int64_t)blockIdx.y * V + v0) * K + i] : 0.0f;
  __syncthreads();

  for (int32_t i_t = 0; i_t < chunks; i_t++) {
    const int32_t t0 = i_t * BT;
    const int32_t last = (t0 + BT < T ? t0 + BT : T) - 1;
    const float g_last = a.g[((int64_t)bos + last) * H + i_h];
    // The state entering the chunk: out as bf16, into shared memory as fp16; w of the chunk.
    uint16_t* h_out = a.h + ((((int64_t)boh + i_t) * H + i_h) * V + v0) * K;
    float* checkpoint = a.checkpoint_state + ((int64_t)blockIdx.y * V + v0) * K;
    for (int i = tid; i < BV * K; i += NW * 32) {
      const float value = master[i];
      h_out[i] = to_bf16(value);
      sm.h[i] = to_f16(value);
      if (i_t == i_c) checkpoint[i] = value;
      const int t = t0 + i / K;
      sm.a[i] = t < T ? to_f16(from_bf16(a.w[(((int64_t)bos + t) * H + i_h) * K + i % K])) : (uint16_t)0;
    }
    __syncthreads();

    // v_new = u - w h^T for the warp's 16 tokens.
    for (int vt = 0; vt < BV / 16; vt++) {
      FragC c;
      wmma::fill_fragment(c, 0.0f);
      for (int kt = 0; kt < K / 16; kt++) {
        FragA fa;
        FragBc fb;
        wmma::load_matrix_sync(fa, (const __half*)(sm.a + warp * 16 * K + kt * 16), K);
        wmma::load_matrix_sync(fb, (const __half*)(sm.h + vt * 16 * K + kt * 16), K);
        wmma::mma_sync(c, fa, fb, c);
      }
      wmma::store_matrix_sync(sm.tile[warp], c, 16, wmma::mem_row_major);
      __syncwarp();
      for (int i = lane; i < 256; i += 32) {
        const int t = t0 + warp * 16 + i / 16, v = vt * 16 + i % 16;
        float value = 0.0f, scaled = 0.0f;
        if (t < T) {
          const int64_t at = (((int64_t)bos + t) * H + i_h) * V + v0 + v;
          value = from_bf16(a.u[at]) - sm.tile[warp][i];
          a.v_new[at] = to_bf16(value);
          scaled = from_bf16(to_bf16(value * expf(g_last - a.g[((int64_t)bos + t) * H + i_h])));
        }
        sm.vt[v * BT + warp * 16 + i / 16] = to_f16(scaled);
      }
      __syncwarp();
    }
    __syncthreads();

    // k of the chunk over w.
    for (int i = tid; i < BT * K; i += NW * 32) {
      const int t = t0 + i / K;
      sm.a[i] = t < T ? to_f16(from_bf16(a.k[(((int64_t)bos + t) * a.key_heads + key_head) * K + i % K]))
                      : (uint16_t)0;
    }
    __syncthreads();

    // h = h exp(g_last) + v_new^T k for the warp's 16 rows of the state.
    const float decay = expf(g_last);
    for (int kt = 0; kt < K / 16; kt++) {
      FragC c;
      wmma::fill_fragment(c, 0.0f);
      for (int tt = 0; tt < BT / 16; tt++) {
        FragA fa;
        FragBr fb;
        wmma::load_matrix_sync(fa, (const __half*)(sm.vt + warp * 16 * BT + tt * 16), BT);
        wmma::load_matrix_sync(fb, (const __half*)(sm.a + tt * 16 * K + kt * 16), K);
        wmma::mma_sync(c, fa, fb, c);
      }
      wmma::store_matrix_sync(sm.tile[warp], c, 16, wmma::mem_row_major);
      __syncwarp();
      for (int i = lane; i < 256; i += 32) {
        float* cell = master + (warp * 16 + i / 16) * K + kt * 16 + i % 16;
        *cell = *cell * decay + sm.tile[warp][i];
      }
      __syncwarp();
    }
    __syncthreads();
  }
}

// The chunks' outputs (flash-linear-attention's `chunk_fwd_kernel_o`): for a chunk, head
// and half of V,   o = (q h^T exp(g) + tril(q k^T exp(g_i - g_j)) v_new) scale.
struct GdnOutArgs {
  const uint16_t* q;        // bf16 (T, Hg, K)
  const uint16_t* k;        // bf16 (T, Hg, K)
  const uint16_t* v;        // bf16 (T, H, V): v_new
  const uint16_t* h;        // bf16 (chunks, H, V, K)
  const float* g;           // fp32 (T, H)
  uint16_t* o;              // bf16 (T, H, V)
  const int32_t* cu_seqlens;      // (N + 1) or null
  const int32_t* chunk_indices;   // (chunks, 2): sequence, chunk in it; with cu_seqlens
  float scale;
  int32_t tokens, heads, key_heads, chunks;
};

struct alignas(32) SharedOut {
  uint16_t q[BT * K];       // fp16
  uint16_t b[BT * K];       // fp16: the state's rows, then k, then v_new (t, v)
  uint16_t a[BT * BT];      // fp16: the masked, decayed q k^T
  float tile[NW][256];
};

__global__ void gdn_chunk_o_kernel(const GdnOutArgs a) {
  extern __shared__ __align__(32) unsigned char raw_shared[];
  SharedOut& sm = *(SharedOut*)raw_shared;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int v0 = blockIdx.x * BV, i_h = blockIdx.z;
  const int64_t H = a.heads;
  int32_t bos = 0, T = a.tokens, i_t = blockIdx.y;
  if (a.cu_seqlens) {
    const int32_t i_n = a.chunk_indices[2 * blockIdx.y];
    i_t = a.chunk_indices[2 * blockIdx.y + 1];
    bos = a.cu_seqlens[i_n];
    T = a.cu_seqlens[i_n + 1] - bos;
  }
  const int32_t t0 = i_t * BT;
  const int key_head = i_h / (a.heads / a.key_heads);
  const uint16_t* h = a.h + (((int64_t)blockIdx.y * H + i_h) * V + v0) * K;

  for (int i = tid; i < BT * K; i += NW * 32) {
    const int t = t0 + i / K;
    const int64_t at = (((int64_t)bos + t) * a.key_heads + key_head) * K + i % K;
    sm.q[i] = t < T ? to_f16(from_bf16(a.q[at])) : (uint16_t)0;
    sm.b[i] = to_f16(from_bf16(h[i]));
  }
  __syncthreads();
  // q h^T for the warp's 16 tokens: kept in fragments.
  FragC from_state[BV / 16], from_chunk[BV / 16];
  for (int vt = 0; vt < BV / 16; vt++) {
    wmma::fill_fragment(from_state[vt], 0.0f);
    wmma::fill_fragment(from_chunk[vt], 0.0f);
    for (int kt = 0; kt < K / 16; kt++) {
      FragA fa;
      FragBc fb;
      wmma::load_matrix_sync(fa, (const __half*)(sm.q + warp * 16 * K + kt * 16), K);
      wmma::load_matrix_sync(fb, (const __half*)(sm.b + vt * 16 * K + kt * 16), K);
      wmma::mma_sync(from_state[vt], fa, fb, from_state[vt]);
    }
  }
  __syncthreads();
  for (int i = tid; i < BT * K; i += NW * 32) {
    const int t = t0 + i / K;
    const int64_t at = (((int64_t)bos + t) * a.key_heads + key_head) * K + i % K;
    sm.b[i] = t < T ? to_f16(from_bf16(a.k[at])) : (uint16_t)0;
  }
  __syncthreads();
  // q k^T, decayed and masked below the diagonal, as fp16.
  for (int jt = 0; jt < BT / 16; jt++) {
    FragC c;
    wmma::fill_fragment(c, 0.0f);
    for (int kt = 0; kt < K / 16; kt++) {
      FragA fa;
      FragBc fb;
      wmma::load_matrix_sync(fa, (const __half*)(sm.q + warp * 16 * K + kt * 16), K);
      wmma::load_matrix_sync(fb, (const __half*)(sm.b + jt * 16 * K + kt * 16), K);
      wmma::mma_sync(c, fa, fb, c);
    }
    wmma::store_matrix_sync(sm.tile[warp], c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
      const int ti = warp * 16 + i / 16, tj = jt * 16 + i % 16;
      float value = 0.0f;
      if (ti >= tj && t0 + ti < T)
        value = sm.tile[warp][i] *
                expf(a.g[((int64_t)bos + t0 + ti) * H + i_h] - a.g[((int64_t)bos + t0 + tj) * H + i_h]);
      sm.a[ti * BT + tj] = to_f16(from_bf16(to_bf16(value)));
    }
    __syncwarp();
  }
  __syncthreads();
  for (int i = tid; i < BT * BV; i += NW * 32) {
    const int t = t0 + i / BV;
    sm.b[i] = t < T ? to_f16(from_bf16(a.v[(((int64_t)bos + t) * H + i_h) * V + v0 + i % BV])) : (uint16_t)0;
  }
  __syncthreads();
  for (int vt = 0; vt < BV / 16; vt++) {
    for (int jt = 0; jt < BT / 16; jt++) {
      FragA fa;
      FragBr fb;
      wmma::load_matrix_sync(fa, (const __half*)(sm.a + warp * 16 * BT + jt * 16), BT);
      wmma::load_matrix_sync(fb, (const __half*)(sm.b + jt * 16 * BV + vt * 16), BV);
      wmma::mma_sync(from_chunk[vt], fa, fb, from_chunk[vt]);
    }
  }
  for (int vt = 0; vt < BV / 16; vt++) {
    wmma::store_matrix_sync(sm.tile[warp], from_state[vt], 16, wmma::mem_row_major);
    __syncwarp();
    float state_part[8];
    for (int i = lane, n = 0; i < 256; i += 32, n++) state_part[n] = sm.tile[warp][i];
    __syncwarp();
    wmma::store_matrix_sync(sm.tile[warp], from_chunk[vt], 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane, n = 0; i < 256; i += 32, n++) {
      const int t = t0 + warp * 16 + i / 16;
      if (t < T) {
        const float decay = expf(a.g[((int64_t)bos + t) * H + i_h]);
        a.o[(((int64_t)bos + t) * H + i_h) * V + v0 + vt * 16 + i % 16] =
            to_bf16(state_part[n] * decay * a.scale + sm.tile[warp][i] * a.scale);
      }
    }
    __syncwarp();
  }
}

extern "C" {
int hi_sm75_gdn_abi() { return 2; }

int hi_sm75_gdn_chunk_o(const GdnOutArgs* a, void* stream) {
  if (a->heads < 1 || a->key_heads < 1 || a->heads % a->key_heads || a->chunks < 1) return -1;
  dim3 grid(V / BV, a->chunks, a->heads);
  gdn_chunk_o_kernel<<<grid, NW * 32, sizeof(SharedOut), (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}

// 0 or a CUDA error. One block a head, sequence and half of V.
int hi_sm75_gdn_chunk_h(const GdnArgs* a, void* stream) {
  if (a->heads < 1 || a->key_heads < 1 || a->heads % a->key_heads || a->sequences < 1) return -1;
  dim3 grid(V / BV, a->sequences * a->heads);
  gdn_chunk_h_kernel<<<grid, NW * 32, sizeof(Shared), (cudaStream_t)stream>>>(*a);
  return (int)cudaGetLastError();
}
}

// Qwen4's n-gram embedding in disk-offload mode (vllm/models/qwen4_exp/nvidia/
// ngram_embedding.py, host_staged_embedding.py): its rows read from files, and the
// kernel through which a decode step's CUDA graph waits for them.
//
// hi_read_rows (host code): a decode step reads ~48 rows of 128 bytes scattered over
// 19 GiB, almost none in the page cache: one readahead request per row first, so the
// drive serves them in parallel, then the reads, as system calls only.
//
// ple_await_rows_kernel: the rows' read is on the step's critical path (0.3-0.4 ms,
// the drive's latency, while the card idles), but the rows are first used at layer 1.
// So the graph is launched before the host reads them, and this kernel, at the
// embedding, waits: `flag` (pinned host memory) turns 1 once the host buffer holds the
// step's rows; the kernel copies them into the device buffer the layer reads and sets
// the flag back to 0. A wait past `timeout_ns` gives up (the rows are then stale) and
// leaves -1 in the flag for the host to report: a step the host never answers cannot
// hang the card.
#include <fcntl.h>
#include <stdint.h>
#include <unistd.h>

static __device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void ple_await_rows_kernel(volatile int* flag, const uint4* host, uint4* dev,
                                      int64_t n16, unsigned long long timeout_ns) {
  __shared__ int ready;
  if (threadIdx.x == 0) {
    const unsigned long long start = global_ns();
    int seen;
    while ((seen = *flag) != 1) {
      if (global_ns() - start > timeout_ns) break;
      __nanosleep(500);
    }
    __threadfence_system();  // the rows' reads after the flag's
    ready = seen == 1;
  }
  __syncthreads();
  if (ready) {  // uncached: the same host addresses hold another step's rows each time
    for (int64_t i = threadIdx.x; i < n16; i += blockDim.x) dev[i] = __ldcv(host + i);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *flag = ready ? 0 : -1;
    __threadfence_system();
  }
}

extern "C" {
// Row i: row_bytes at offsets[i] of fds[i], into out + i * row_bytes. 0, or i + 1 for
// the first row that came back short.
int hi_read_rows(int n, const int64_t* fds, const int64_t* offsets, int64_t row_bytes,
                 uint8_t* out) {
  const int64_t page = sysconf(_SC_PAGESIZE);
  for (int i = 0; i < n; i++) {
    const int64_t first = offsets[i] / page * page;
    const int64_t end = (offsets[i] + row_bytes + page - 1) / page * page;
    posix_fadvise((int)fds[i], first, end - first, POSIX_FADV_WILLNEED);
  }
  for (int i = 0; i < n; i++) {
    int64_t done = 0;
    while (done < row_bytes) {
      const ssize_t got = pread((int)fds[i], out + i * row_bytes + done, row_bytes - done,
                                offsets[i] + done);
      if (got <= 0) return i + 1;
      done += got;
    }
  }
  return 0;
}

// 0 or a CUDA error. `flag`, `host`: pinned host memory (device-visible under UVA);
// `bytes` a multiple of 16, both buffers 16-byte aligned.
int hi_ple_await_rows(int* flag, const void* host, void* dev, int64_t bytes,
                      int64_t timeout_ns, void* stream) {
  if (bytes % 16 || (uintptr_t)host % 16 || (uintptr_t)dev % 16) return -1;
  ple_await_rows_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
      flag, (const uint4*)host, (uint4*)dev, bytes / 16, (unsigned long long)timeout_ns);
  return (int)cudaGetLastError();
}
}

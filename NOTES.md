# Notes

Facts, gotchas and the reasons behind the choices, so they are not re-derived.

## Machine

- This fork: a modded RTX 2080 Ti (sm75), 22 GB, native Linux, 32 GB of RAM, PCIe 3 x16.
  616 GB/s, fp16 tensor cores only (no bf16, no FP8), 64 KB of shared memory per block.
  Most measurements below this list (and in NOTES generally) come from upstream's machine
  and say so where they matter; Turing ones name the 2080 Ti.
- Upstream's machine: RTX 3090 Ti (sm86), 24 GiB, undervolted to 350 W; bf16 tensor cores unlocked: 102 TFLOPS
  measured on a cuBLAS GEMM (stock ~40), 904 GB/s copy bandwidth. Decode is
  bandwidth-bound; the unlock helps prefill.
- 16 cores / 32 threads: builds and servers are pinned to CPUs 0-30 (`taskset`).
- Fedora 44: gcc 16 is the default and nvcc 13.3 rejects it; everything that compiles
  CUDA (the vLLM build, FlashInfer's JIT at first use) needs `CC=gcc-15 CXX=g++-15
  NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-15"` (set in `start.sh` and the scripts).
- `/dev/shm` is 52 GB, enough for the 36 GiB KV CPU tier. RAM 62 GB.
- The GPU drives no display: all 24 GiB are free when nothing runs.

## Model (config.json, vLLM's inkling2 code)

- 24 layers, layers 6-17 run 3 passes with shared weights: 48 layer visits per token.
  Each pass has its own KV and conv-state caches; passes 2-3 blend the previous pass's
  messages through rank-64 controllers.
- 20 sliding-window layers (1024) + 4 global (5, 11, 17, 23): 8 global layer visits
  hold the long-context KV, 16 KiB/token in FP8.
- 128 experts, top 8, hidden 2304, expert intermediate 1152 (w13 interleaves gate/up
  rows). Released experts: NVFP4 layers 0-19, MXFP8 layers 20-23.
- Reasoning is always on to some degree (`reasoning_effort`, minimum "none" in the
  chat template still reasons a little); the model reasons in English even for
  Italian prompts. Tool calls: `--tool-call-parser inkling`; reasoning:
  `--reasoning-parser inkling`.
- Images: 40 px patches, 2x2 merge: tokens ~ (w/40)*(h/40). A4 at 147 ppi ~1.3k
  tokens, at 300 ppi 5.5k.

## Why these choices

- **GPTQ, not AWQ**, for the experts: AWQ's input-channel scaling cannot be folded on
  this architecture (w13's input is shared by all 128 experts and all 3 passes behind
  one norm; w2's would fold into the up rows through a tanh softcap). The format is
  still AWQ-layout INT4 g128 asymmetric for Marlin. No bf16 master exists: GPTQ runs on
  the dequantized NVFP4/MXFP8 weights, ~10-13% weight-space error, judged by output KL.
- **FP8 E4M3 KV, emulated, instead of int8 per-token-head**: the model is built for a
  unit-scale FP8 cache (K L2-clipped, V RMS-normalized), the authors' own default on
  DGX Spark; reuses their layout and numerics. The decode trick that made it cheap:
  E4M3 bits shifted into FP16 fields are exactly value * 2^-8 (subnormals too), so the
  attention MMAs run in fp16 and the 2^8 goes into the softmax scale (K) and the
  output (V). Two earlier decodes (via fp32, via integer bf16 bits) were 2-7x slower.
- **Where a decode step goes** (nsys, `bench/profile_spec.sh`, 6 requests, 22.4 ms): Marlin experts 12.0 ms (at bandwidth: ~60 of 128 experts per layer visit, measured
  on captured routing; same-domain requests share only ~7% more), `_w8_kernel` 3.6 ms
  (qkvr, o, the LM head: the small matrices stay at 300-500 GB/s whatever the tile),
  drafter W4 1.4 ms, attention 0.8 ms, the loop's small kernels ~3 ms. The GPU is never
  idle (wall within 1 ms of kernel time) except the 1.5 ms per step of synchronous
  scheduling at one request (async off at 262k).
- **Decode attention, full layers: at least two CTAs per SM.** One request (8 KV heads) had
  10 splits, one CTA per SM, ~570 GB/s on the KV; 21 splits: +3% decode at 32k, +10% at
  128k. 40 or 80 splits gain nothing more.
- **Warm-up requests at boot** (`scripts/warmup.py`, `WARMUP=1`): vLLM's warmup leaves out
  prefills of 65-256 tokens, over 256 not a multiple of 16, a full chunk, and the LM head at
  verify row counts (outside the graphs). Requests at those shapes after `/health`: 14 s on a
  cold Triton cache, 4 s warm; afterwards real traffic compiled one small kernel.
- **INT8 attention on a Triton GEMV, not Marlin**: Marlin W8A16 at one token reached
  ~45% of bandwidth on these small matrices, slower than the bf16 GEMV it replaced.
  The Triton kernel (`ops/linear_w8.py`) reaches 80-90%, and
  projects a full layer's q/k/v (three different inputs) in one launch.
- **Turing, INT8 linears of 1-8 rows on `mma.sync`, not the dot-free GEMV**
  (`kernels/sm75/w8_gemm.cu`): the GEMV does every multiply-add on FMA and at verify size
  (5-8 rows) was compute bound at ~290 GB/s. m16n8k8 with the weight as A (16 channels x 8
  inputs, the rows as N): qkvr 69 -> 41 us, wo 37 -> 18, LM head 1630 -> 840 (~550 GB/s);
  decode at 90k 42.9 -> 39.4 ms a step. Codes go to fp16 exactly (byte_perm under 0x64,
  minus 1152); each group of 128 inputs sums into fresh fp32 accumulators, then takes its
  scale in fp32, so only the summation order changes (decode KL against the GEMV within
  run-to-run noise). One row: a tie on the large matrices, so they keep the GEMV there.
  A block is 4-8 warps splitting K over one 16-channel tile, summed in warp order (outputs
  repeat bit for bit).
- **Turing, sliding-window decode on a register kernel** (`rel_decode_kernel` in
  `kernels/sm75/rel_attention.cu`): a local layer's decode launch moves ~2 MB but took
  ~77 us on Triton (5 tokens, 1024-key window) and as long on the phased wmma kernel (~10
  phases an iteration through shared memory, Q and the relative logits read element by
  element); the draft's 8-token block 420 us. One-warp blocks keep Q, S, P and O in
  registers: m16n8k8 with a dim permutation on both operands (16-byte loads), S's
  accumulators reused as P's A fragments, the output columns mapped so that a lane holds 32
  contiguous dims (16-byte stores: 4-byte ones 512 bytes apart took half the launch).
  17 us and 18 us; decode at 90k 39.4 -> 36.0 ms a step. 17 splits (two 32-key iterations
  each) against 34: 1 us slower, half the partials for the combine.
- **Turing, full-layer decode on the same register kernel**, not the phased one: at 90k
  keys and 5 tokens 1281 -> 364 us a launch (506 GB/s of KV), 8 tokens 1874 -> 594, and
  faster at short context too (600 keys 74 -> 23); decode at 90k 36.0 -> 27.0 ms a step.
  8 one-warp blocks per SM (249 registers a thread: 8 warps an SM), counting the 16-row
  tiles along the tokens: 68 splits at one request and 5 tokens (34: 440 us, 85: 547 us,
  past a whole wave). 8 tokens run two tiles that each read the KV (594 us against 364):
  a block of two warps sharing the loads is the next step for k=7 verifies.
- **Turing, prefill attention on a register kernel too** (`rel_prefill_kernel`), not the
  phased wmma one: at 90k context the phased kernel was 69% of a prefill (747 of 1090 ms
  per 1000 tokens, ~7 TFLOPS against cuBLAS's ~45 on this card). Each warp keeps its 16
  rows' Q, S, P and O in registers (m16n8k8, online softmax, as in decode); a block's 4
  warps share K and V, decoded to fp16 once per iteration into shared memory, XOR-swizzled
  by key and read with `ldmatrix` (`.trans` for V), the next iteration's bytes loaded into
  registers meanwhile. A 2048-token chunk: full layer at 90k 327 -> 67 ms (33 TFLOPS),
  window layer 5.0 -> 1.2 ms. Tiles every row sees whole skip the mask; full layers use
  64 keys an iteration, window layers 32 with their relative logits read before the
  products (the other way round each costs the other kind 4-15%: registers).
  Teacher-forced KL is the right check here (scoring is prefill) and repeats bit for bit,
  so any change in summation order shows: old against new kernel median 5e-4 (short
  corpus) and 1e-3 (two 24k-token documents), mean 0.004 and 0.078. Triton's attention is
  as far from either (old 0.0039 / 0.0808 mean, new 0.0038 / 0.0773): this model turns
  attention rounding at 1e-4 into that much KL through its loops and expert routing, and the
  new kernel is the closer one to Triton per row (2e-4 against 4.5e-4 on live inputs).
  Every pair of the four variants scored (Triton, phased, register with 64 or 32 keys for
  window layers) lands at 0.0038-0.0043 / 0.077-0.081 mean, median 5e-4 / 1e-3: as served
  (32 keys), 0.0043 / 0.0782 against Triton.
- **Turing, the separate q/r prologue launch at one token a program over 128 columns**
  (`_qr_rel_kernel`, chunks of 2048+ tokens): 1490 -> 529 us a launch, the same bits (any
  tiling of its 4 warps keeps each value's summation order; 1, 2 or 8 warps change the
  bits). Its FMA dot at 8 tokens over 256 columns ran ~6x slower than its 134 MB of
  writes. Prefill 8k 2,628 -> 2,792 tok/s, 90k 2,011 -> 2,104 (profiled).
- **Turing, INT8 linears above 64 rows: dequantized in one launch, the product written
  into `out`** (`_w8_dequant_kernel`, `torch.mm(out=)`), not `q.to() * scale.to()` and a
  copy: 3 elementwise launches and a copy a linear were 16 ms per 1000 prompt tokens; now
  5.7. The same bits (an int8 code and an fp16 scale multiply exactly in fp32, rounded
  once; every code x every bf16 scale checked). A linear 15-30% faster; prefill 8k 2,792
  -> 2,896 tok/s, 90k 2,104 -> 2,164. The dequantized weight is still written and read
  once a chunk (a W8A16 tensor-core GEMM would skip it, with other summation order).
- **Marlin for the experts**: the best MoE W4A16 kernel available here; at decode it reads
  ~900 GB/s.
- **The sconv conv-state cache holds only each step's tail** (`SconvStateManager`): the
  conv reads cached taps only for a step's first 3 tokens, so a step needs real blocks for
  the window, the drafts in flight and one prefix-hit alignment (64 tokens), not for its
  whole prefill chunk. Plus the window below the shared-prefix junction vLLM detects (where
  requests with the same system prompt diverge): without it they would hit only when a step
  happens to end there (`bench/prefix_hit.py`).
- **Host memory in the KV's address range**: `cuMemCreate` with a `HOST_NUMA` location maps
  beside device pages (VMM), and Triton kernels read it unchanged at ~25 GB/s. Decode reads a
  block once per step; prefill attention reads the KV once per query tile, so host pages must
  be staged on the GPU first (FOLLOWUPS, "Tried and dropped").
- **Embeddings via UVA** (HyperQwen's `qwen3_5-embed-uva` mechanism): only the looked-up
  rows cross PCIe; frees ~23k tokens of KV.

## DSpark (speculative decoding)

- **It is a block drafter: it always drafts 7 tokens** (`num_speculative_tokens` must be
  the checkpoint's block size - 1). How many the target *verifies* is set separately with
  vLLM's dynamic speculative decoding, `num_speculative_tokens_per_batch_size`
  (`start.sh` `SPEC_K`); the runner truncates the drafts.
- **A verify step is expensive on this MoE**: 1 + k tokens per request touch far more
  experts than one token (k=7 at one request: Marlin 6.5 ms vs 2.3 ms; the whole step
  15.2 ms vs 7.5). Long windows only pay on predictable text (struct, quoting); chat and
  prose want k=2-3. Hence the per-batch-size schedule.
- **Drafter cost, one request, before the HyperInkling changes: ~2.5 ms of a 7.5 ms
  step.** Base logits over the full bf16 head (0.93 GB, ~1 ms), seven Markov steps each
  reading the folded `(vocab, 256)` projection (7 x 103 MB, 0.85 ms), three dense bf16
  layers (~0.6 ms). Now: base logits through the shared INT8 head, the fold in INT4
  (`HYPERINKLING_DSPARK_FOLD=w4`), the layers in INT4 g128 RTN (`HYPERINKLING_DRAFT_W4`,
  `ops/linear_w4.py`). The bf16 head is no longer kept (0.86 GiB back).
- **Drafter quantization only moves acceptance, never output** (the target verifies every
  draft). Measured on counting (bench/copy_test.py): 6.7 tokens/step all-bf16, 6.6 with
  INT8 head + INT4 layers + INT4 fold.
- **Do not screen the Markov head on the base logits' top-k.** The base logits of later
  block positions are weak; the right token comes from the Markov bias and is often
  outside the base top-64 (counting fell from 6.6 to 2.9 tokens/step). And the head has
  pad rows past `vocab_size` (200,058 of 201,024) that the full path slices off.
- **Acceptance on free text is low by nature**, not a port bug: the original NVFP4
  checkpoint with everything bf16 gives the same 2.3 tokens/step at k=7 as ours, and
  counting reaches 6.7 of 8. Most served tokens are reasoning (English, free text).
- **Memory with DSpark**: +0.3 GiB of weights (INT4 drafter and fold; its Markov
  embedding goes to host RAM) and the draft's global layer in the KV (+2 KiB/token in
  FP8 on the target's 16).
- **Decode CUDA graphs must be given in requests**, `decode_cudagraph_capture_request_sizes`:
  the deprecated token sizes `[1..6]` cover no 8-token speculative decode batch, and vLLM
  then silently runs decode without graphs. A batch larger than every captured size runs
  eagerly too: `start.sh` derives the sizes from `MAX_SEQS` (every count to 8, then steps).
  At 12 requests that is 650 vs 381 tok/s against sizes 1-6, for ~1.5k tokens of KV.
- **A drafter-only INT4 copy of the LM head for the base logits does not pay**:
  393 vs 550 us at 7 rows, worse from 21 rows up (the W4 kernel reaches
  ~500 GB/s against INT8's ~900 on this 201k x 2304 shape), -1.5% step time at one
  request for 0.23 GiB (~12k tokens of context). Revisit only with a faster W4 GEMV.
- **Drafter KV in FP8 needed the drafter's `Attention` to get a cache config** (without
  one it is always bf16, whatever `kv_cache_dtype` the speculative config says) and a
  FlashAttention impl that only writes KV (FlashAttention refuses fp8 on SM8x; the draft
  attention runs in `block_decode_attention`, which reads the emulated E4M3 cache). Its
  pages then pack with the target's instead of being padded to them.
- **Longest request** (DSpark, vision tower on the GPU, 8 requests, FP8 KV): 268k,
  285k with async off (`docs/memory_matrix.tsv`). The global layers hold almost all of it; async scheduling costs
  ~17k tokens (two in-flight tails) for +3-4% decode.
- **Measure the context limit with `MAX_LEN=auto`.** vLLM checks a fixed limit before the
  warmup (without the transient activations and CUDA graphs, ~1.5 GiB here, so its estimate
  is optimistic) and again after it; `--max-model-len -1` fits the limit after warmup in one
  boot. That needs nothing sized by `max_model_len`: the drafter computes its RoPE angles
  instead of a table (a 1M table would cost ~25k tokens).
- **Vision tower in host RAM** (`HYPERINKLING_VISION_HOST=1`, each layer copied in before
  it runs): +27 ms per A4 page at 150 ppi, and as much context as no vision at all.
- **vLLM's adaptive verification does not run on Inkling**: it needs decode graphs with
  per-request query lengths, and `InklingSconvBackend` declares none. What would have to
  change (sconv builder, the decode combine kernel's row bound, ...) is mapped in a code
  investigation (docs/varlen-decode-investigation.md, FOLLOWUPS 7). `adaptive_k.py` chooses one length per step instead,
  on by default with candidates 2,4,7 (~5k tokens of decode graphs; 1,2,3,4,5,7 costs
  ~14k and no longer fits 262k with the vision tower on the GPU, for little more speed).
- basalt (jesdga95/basalt, MIT, Blackwell only) runs the same drafter: its draft policy
  picks each window by expected tokens per ms, from stated per-draft chances
  (`include/basalt/spec/draft_policy.hpp`); vLLM's `enable_adaptive_verification` is the
  same idea.

## DFlash2 (the default drafter since 2026-11-29; `SPEC=dspark` for DSpark)

- **Default**: `start.sh` takes DFlash2 when `models/Inkling-2-Mini-DFlash2` is there and
  DSpark otherwise; `scripts/serve.sh` asks for it. With INT8 draft linears it is faster on
  everything measured (one request 125 / 155 / 220 / 106 / 156 tok/s on chat, code,
  structured, prose, doc against DSpark's 87 / 131 / 179 / 84 / 115; six requests 299
  against 219, with async scheduling on; remeasured 2026-11-30 with it off as served,
  two runs each: 261 / 275 against 214 / 244, see the README; the agentic suite 93-94 of 95) and holds less: at two slots with a desktop
  on the card 123k tokens against 137k. Async scheduling off gives 144k (two steps in
  flight each hold caches) at no cost for one request (24.2 ms a step either way) and 2-6%
  at six, so `serve.sh` runs DFlash2 with `ASYNC=0` (and `MAX_LEN=100000`, the owner's margin). `NBT=1024`
  gives 153k but prefills 13-17% slower (8k: 3,264 -> 2,705 tok/s). Verify lengths 4,7 in
  place of 2,4,7 change neither the speed nor, at two slots, the context.
  Its prefill is DSpark's within the noise of a run: back to back on 2026-11-30 (DSpark,
  DFlash2, DSpark) 8k 3,650 / 3,422 / 3,594 tok/s and 90k 2,534 / 2,516 / 2,496; another
  DFlash2 run that hour read 3,630 / 2,485. ("4-10% slower", first written here, set
  3,264 against 3,371-3,617 from runs hours apart: the card's state moves a prefill figure
  by that much. Compare back to back, with the clock logged.)
  The wizard (`scripts/wizard.py`) offers DFlash2 first, then DSpark or none. Its memory
  table has no DFlash2 rows: the context shown is DSpark's moved by the differences
  measured here at two slots (`TURING_DFLASH2`: -14k, async off +20k, chunk 1024 +30k), and
  on Turing it proposes async off, as `serve.sh`. Compose downloads the drafter when the
  `.env` says `SPEC=dflash2`.

- **`incoai/Inkling-2-Mini-DFlash2`** (a separate 1 GB download into
  `models/Inkling-2-Mini-DFlash2`, `DFLASH2_MODEL`): 5 layers with a 2048-token window, 16
  candidates per position and a selector that walks them. Ported from Pento95/HyperInkling
  0.1.6 (the Inkling2 DFlash2 speculator, `BlockDraftImpl`, `claim_candidates`); its NOTES
  have the three fixes to vLLM's generic path.
- **On Turing the drafter's stream does not fit fp16.** The bf16 draft's residual stream and
  the second halves of its grouped convs reach 5-7e4 in the last layer (fp16 stops at 65504):
  as a plain fp16 cast 80% of the draft steps had NaN rows and acceptance was ~2 tokens a
  step, with no error anywhere. `_widen_residual` (`speculator.py`) keeps the stream and those
  conv outputs in fp32 up to the next RMSNorm, whose output is of unit scale and goes back to
  fp16 (`tests/test_dflash2_fp16.py`). The kernels were never the problem (a torch reference
  attention and an fp16 head gave the same acceptance): to find a silent draft fault, run with
  `EXTRA_ARGS='--compilation-config {"mode":0,"cudagraph_mode":"NONE"}'` and hook the layers.
- **The draft layers are built on the KV-write-only backend** (`qwen3_dflash.DRAFT_ATTN_BACKEND`):
  vLLM selects the Triton backend on Turing, which refuses the fp8 cache; and `BlockDraftImpl`
  reads the activations' queries (`supports_quant_query_input` off), or `Attention` casts them
  to fp8, which Triton cannot compile for sm75. Draft linears stay fp16 on cuBLAS
  (`HYPERINKLING_DRAFT_W4=0`: Triton has no tensor-core MMA here).
- **Measured** (2080 Ti, `bench/spec_bench.py` at temperature 0, DSpark -> DFlash2): chat 82 ->
  116 tok/s, code 124 -> 135, structured 169 -> 193, prose 80 -> 103, 6 requests 169 -> 215
  aggregate (2.53 -> 3.45 tokens a step). `context_bench.sh`, one request: 8k 103 -> 127 tok/s,
  87k 108 -> 116. It costs KV: 84.5k tokens against 109.9k at 8 slots, 110k against 136k at
  one (the fp16 drafter is ~0.75 GB), which is why DSpark stays the default.
- **INT8 drafters on Turing** (2026-11-29, `HYPERINKLING_DRAFT_W8`, default on there): both
  drafters' linears as INT8 on the target's `mma.sync` W8 kernels (their 8 rows a request
  fit the 1-8 row kernel, six requests' the 9-64 row one). ~9k tokens of context each:
  DFlash2 85.5k -> 94.8k, DSpark 109.9k -> 119.1k at 8 slots. `spec_bench.py` at
  temperature 0, 6 requests: DFlash2 281 -> 310 tok/s, DSpark 219 -> 227; one request
  DFlash2 117/153/212/103/145 -> 120/152/212/113/149 (chat, code, structured, prose, doc),
  DSpark 86/119/174/83/109 -> 92/135/177/87/118. Tokens a step unchanged.
- **Not retuned**: `HYPERINKLING_SPEC_ADAPTIVE=2,4,7` was chosen for DSpark; a fixed 7 was
  faster on code, structured output and quoting (208 against 193 tok/s on JSON).

## Turing: prefill experts (`kernels/sm75/moe_int4.cu`)

Measured on the 2080 Ti (2026-11-29), and what the kernel is built on:

- vLLM's sm75 Marlin already accumulates in fp16 (`use_fp16_accum`): there is no
  fp32 -> fp16 lever to pull. A probe (ones times 1.0625 over k = 2304) returns 2424
  for 2448.
- `mma.sync` m16n8k8 runs at 93 TFLOPS with fp16 accumulators and 47 with fp32: the 2:1
  is the card's, the level is that day's. The same probe (`kernels/probes/mma_rate.cu`)
  read 123 and 61 a day later (1830-1860 MHz, 52-66 C, under 210 W, steady for a
  minute), and the card's state on the 29th was not recorded: read this section's
  TFLOPS against that day's 93, not as limits of the card. A real prefill holds the
  card at its 250 W limit: 1590-1690 MHz at 76-77 C. cuBLAS
  fp16 GEMM sits at the fp32 rate (46); Marlin MoE at 44 on full 64-row blocks, 37 on
  real rows (it pads each expert's rows to a block: 23% at a 2048-token step).
- A warp is bound to one of the SM's four tensor units: one warp gives 22 TFLOPS, four
  88, six 71 (two units serve two warps and the others idle). Blocks need a multiple of
  four warps with equal work.
- Next to `mma.sync`, an integer instruction costs about 1/8 of one, an fp16 multiply or
  subtract about 1/3, a float -> half conversion the same; fp32 arithmetic and half ->
  float are free. So the INT4 dequantization (two fp16 ops a pair of weights) is the cost
  to share out: per warp in registers, the kernel stops at 53 TFLOPS.
- A block whose warps all stage at once (global loads, `__syncthreads`) idles its SM:
  one block of 8 warps an SM gave 41 TFLOPS, two blocks (under 32 KB of shared memory and
  128 registers each) 59-61. `-maxrregcount=128` is part of the build: at 136 registers
  the same kernel runs at 40.
- Summing all of k in fp16 is 2.5e-3 from fp64 at k = 2304 (Marlin 1.8e-3); segments of
  576 give 1.3e-3 but each boundary writes and reads back the sums (+10% a boundary,
  memory bandwidth). On two 24k-token documents the three settings are as far from each
  other as from Marlin (mean KL 0.075-0.079, median 1e-3, the floor of any summation
  change in this model), so the default is no segments (`HYPERINKLING_SM75_MOE_SEGMENT`).
- A task of few rows costs almost a full one (same dequantization), so an expert's last
  rows up to 48 stay on Marlin in blocks of 16-48, and steps under 1024 tokens entirely.

One request, DSpark: 8k prefill 2,886 -> 3,268 tok/s, 90k 2,168 -> 2,378. Quality battery
with the kernel from 512 tokens: GSM8K 0.975, tool calls 0.595, DocVQA 0.936 (Marlin 0.965,
0.605, 0.936; noise 1-3 points).

## Turing: decode step, what is left (2026-11-29)

Kernel time of one decode step, torch profiler, DFlash2. One request at 8k (25.0 ms): Marlin
experts 10.1, INT8 linears and LM head 6.7, draft linears (fp16, cuBLAS) 1.9, attention 1.8,
about 600 launches of small kernels 3.5; 1.9 ms outside kernels. Two thirds of the step is
reading ~10 GB of weights at the card's memory bandwidth: only fewer bytes help there
(INT8 draft linears; lower precision in the target is a numerics change).

Six requests (50 ms a step): the INT8 linears were 18.7 ms on the Triton GEMV, since the
tensor-core kernel stopped at 8 rows; `w8_gemm_rows_kernel` takes 9-64 rows (6 requests:
DSpark 177 -> 219 tok/s, DFlash2 213 -> 281; quality battery at 6 jobs 0.965 / 0.625 /
0.927). Marlin is the other 18 ms there.

Verify lengths for DFlash2: the adaptive policy's own runs differ by more than its
candidates do (code 135 and 164 tok/s on two runs of 2,4,7), so 4,7 / 3,5,7 / a fixed 7
could not be told apart on speed; 4,7 holds one CUDA graph less (~4k tokens of context).

## Agentic checks and reasoning effort (`evals/agentic_bench.py`, 2026-11-29)

95 original tasks, no download: `code` 32 (hidden asserts run the answer), `calls` 26 (one
turn, eight tools: parallel calls, typed arguments, no tool when none is needed), `chain`
24 (a database behind six tools, 3-60 calls over several turns), `fix` 13 (a repository
with a failing test and list / read / write / run-tests tools). `selfcheck` proves every
reference against its own check without a server. It found the stray `!` below within its
first hour; the battery in `bench/` is greedy and single-turn and could not.

Reasoning effort (`reasoning_effort`, a request field; the chat template's default is 0.9)
against temperature, DSpark defaults, one run each, passed of 95 (code / calls / chain /
fix), replies that ended at the 8192-token limit, tokens generated, seconds at 6 jobs:

| temperature | effort | passed | code | calls | chain | fix | out of tokens | tokens | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.1 | 94 | 31 | 26 | 24 | 13 | 0 | 51k | 162 |
| 0 | 0.3 | 92 | 31 | 25 | 23 | 13 | 0 | 57k | 175 |
| 0 | 0.7 | 93 | 30 | 26 | 24 | 13 | 0 | 73k | 236 |
| 0 | 0.9 | 91 | 28 | 26 | 24 | 13 | 2 | 105k | 368 |
| 0.6 | 0.1 | 95 | 32 | 26 | 24 | 13 | 0 | 52k | 189 |
| 0.6 | 0.3 | 94 | 31 | 26 | 24 | 13 | 0 | 58k | 213 |
| 0.6 | 0.7 | 94 | 31 | 26 | 24 | 13 | 0 | 77k | 280 |
| 0.6 | 0.9 | 90 | 28 | 25 | 24 | 13 | 3 | 115k | 421 |

- The default 0.9 is the worst and costs twice the tokens: its extra failures are replies
  that never leave the reasoning (a sentence repeated to the limit, or edge cases weighed
  without end). `tokenize_expr` at temperature 0 and effort 0.9 loops 3 times of 3, with or
  without speculative decoding and on the code paths of before this date: the model's own.
- 0.1, 0.3 and 0.7 cannot be told apart here (one task is one point, one run each), and
  three suites sit at or near 100%: the suite is a regression gate, not a ranking of
  efforts. `REASONING_EFFORT` in `start.sh` sets the server's default for requests that
  name none (unset: the template's 0.9); a request's own value wins.

## Gotchas met

- **Spilled registers keep the card's memory for good (Qwen4, fixed 2026-12-10)**: the CUDA
  driver sizes a context's local memory, a stack a thread (`cudaLimitStackSize`), to its
  largest launch so far and never shrinks it: (bytes - 1,024) x 1,024 threads x 68 SMs of
  the 2080 Ti's memory. Triton spills on sm75 (its `tl.dot` runs on FMAs and holds whole
  tiles in registers), and Qwen4's server held 10,336 bytes a thread from its warm-up on:
  620 MiB of the card. The delta rule's warm-up handed `cu_seqlens` without
  `chunk_indices`, so the library's k k^T and w, u (`gdn_sm75.takes_prep`) gave way to
  flash-linear-attention's Triton kernels (`recompute_w_u_fwd`, 10 KB); segments under 64
  tokens took them in serving too, the sparse attention's split-K ran rows under 32 on
  one warp (5 KB), and the index's kernels for two requests in a step 2.1-2.3 KB. Now the
  library takes every length and row count, the warm-up passes chunk indices, and on
  Turing the index runs 8 rows on 8 warps (prefill) and 4 warps (decode), 5x and 2.5x
  faster: the stack stays at 1,024, the card holds 20,695 MiB after the start instead of
  21,315 (21,261 after a 390k prompt instead of 21,879), speeds and answers unchanged
  (`tests/test_qwen4_kernels.py` fails on the old dispatch). Found with a thread in the
  engine reading `cudaDeviceGetLimit(cudaLimitStackSize)` (1,024 -> 4,384 -> 10,336 in the
  warm-up) and a boot with an empty `TRITON_CACHE_DIR`, whose cubins
  `cuobjdump -res-usage` lists with their STACK bytes; a variant a warm-up compiles but
  never launches costs nothing. Still Triton: the decode attention over HiSparse rows
  (`valid_counts`), whose one-warp programs would come back at 13 decode rows or more
  (five requests of three).

- **Stray `!` in sampled output (fixed 2026-11-29)**: with the context lookup on and a
  temperature above 0, DSpark answers carried a `!` (token id 0) where none belonged
  (`in_quotes! = False`): 10 of 64 code answers at temperature 0.6. `_point_mass_kernel`
  (`ops/lookup.py`) filled a lookup draft's row of the draft-logits cache with -inf and then
  stored 0.0 at the token; in Triton the scalar store and the other warps' fills are not
  ordered, so now and then the row stayed all -inf. The rejection sampler rejects such a
  draft (its log q is NaN) and resamples from a residual that is -inf everywhere: argmax
  0. Temperature 0 never showed it (greedy verification does not read the row), which is
  why no earlier check did: every quality run here was greedy. One store an element now
  (`tests/test_lookup_point_mass.py` fails on the old kernel). Any kernel that writes a
  default and then one element must do it in one store. The same file serves upstream's
  sm86 build.

- **Padding rows broke the sconv tile skip** (upstream code): above 256 tokens `_sconv_kernel`
  skips the cache loads of a tile unless its last row's request starts within W-1 rows, and
  padding rows had `query_start = 0`. A padded batch whose real tokens end mid-tile lost
  the cache taps of the last request. Padding rows now start at `num_actual_tokens`
  (`inkling/nvidia/ops/sconv.py`; `tests/test_sconv_padding.py`).
- **`git am` drops a bracketed subject prefix**: `scripts/setup-vllm.sh` uses
  `--keep-non-patch`, or the commit loses `[hyperinkling]` and `build-image.sh` refuses it.

- **Images above the profiled size hang forever.** vLLM accepts an image only if it fits
  the encoder compute budget, max(prefill chunk, largest profiled image). Inkling
  profiled 2048 px squares (2704 tokens) and `--limit-mm-per-prompt` width/height can
  only shrink that, so an A4 page at 300 ppi (5488 tokens) passed validation and then
  waited with no error. Fixed in `processing.py` (the override can grow the profiled
  page up to 4096 px); `start.sh` sets `IMAGE_MAX_W`/`_H` and `--encoder-cache-size`.
- **`disable_any_whitespace` did nothing for Inkling**: its parser wraps JSON in a structural
  tag, where the xgrammar backend ignores the flag (vllm#68990; drop our part when it merges).
- **The KV CPU tier needs prefix caching on**; it worked first time with Inkling's
  hybrid groups.
- **Greedy output depends on the verify length.** Each `SPEC_K` runs different kernel
  shapes, so near-ties resolve differently: compare a speculative change against `SPEC=off`
  (or the same `SPEC_K`), never across k.
- **Run-to-run repeatability**: `moe_align_block_size` puts an expert's rows in atomic order;
  past `block_m` rows a row lands in another Marlin block and its result moves by 1 bf16 ulp,
  which flips experts down the sequence. `order_rows` (`ops/moe_marlin.py`,
  `HYPERINKLING_MOE_ORDER`, 0.44% of a step at 6 requests, nothing at 1) sorts them: the
  original against itself is KL 0 at every position (prefill, one request at a time, no
  speculation, no prefix cache). Generation with the served defaults is not repeatable, even
  one request at a time (8 greedy prompts twice: 2 with the same tokens): the adaptive verify
  length follows wall time and the drafts are sampled, so kernel shapes change. Not isolated. `bench/diverge.py` finds the first differing layer visit.
- **KL: compare medians.** A small numeric difference flips an expert and the rest of the
  sequence follows, so a few positions dominate the mean. Image-pad positions must be excluded
  (token id 200054; prompt_logprobs are keyed by token id).
- **Doubling calibration (332k tokens) changed nothing** measurable vs 166k.
- **`--uvicorn-log-level warning` hides "Application startup complete"**: wait on
  `GET /health` instead. Every wait gets a deadline.
- **`pkill -f '<pattern>'` kills the calling shell** when the pattern is in its own
  command line: use `pgrep -f '[v]env/bin/vllm serve'`.
- **Nsight `stop_profile` blocks for a minute or more** while the report is written; the
  server keeps serving. A killed API server under nsys can linger without the GPU:
  check `nvidia-smi --query-compute-apps` and the port owner before trusting a restart.
- **Client-side benchmarks with a shared prefix under-report prefill**: most of the prompt
  is served by the cache. Use `bench/metrics_window.py` for server-side numbers.
- **Mean TTFT under 6-way load is mostly queueing** when more than `MAX_SEQS` requests
  are offered.

## Data

- Calibration sources (one file each, `data/calib-src`): NousResearch/hermes-function-
  calling-v1 (Apache-2.0), pixparse/docvqa-single-page-questions (MIT),
  ise-uiuc/Magicoder-Evol-Instruct-110K (Apache-2.0), wikimedia/wikipedia 20231101.it
  (CC-BY-SA), HuggingFaceH4/ultrachat_200k (MIT).
- `bench/quality_battery.py` and `bench/extract_bench.py` run on public data
  (`bench/quality-data/`, downloaded by `quality_battery.py download`).

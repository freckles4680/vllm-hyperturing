"""Qwen4's Turing kernels (kernels/sm75/qsa_attention.cu) through the stack's bindings:
the sparse attention over an FP8 and a 4-bit cache against an fp64 attention on the
cache's own values, and the index's decode scores.

Needs the Qwen4 stack's vLLM (`vllm.turing`, venv-qwen4), its library
(`STACK=qwen4 scripts/build-sm75-kernels.sh`) and a GPU: skipped elsewhere.

    venv-qwen4/bin/python -m pytest -q tests/test_qwen4_kernels.py
"""

import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("vllm.turing")
LIB = Path(__file__).resolve().parent.parent / "venv-qwen4/hyperinkling_sm75.so"
os.environ.setdefault("TURING_SM75_LIB", str(LIB))
from vllm.turing import qsa_sm75  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or qsa_sm75.library() is None, reason="needs a GPU and the sm75 library"
)


def index_case(rows, pages=80, used=57, page=544, blocks=100):
    """Random compressed keys in a paged cache, `used` of the request's pages mapped."""
    g = torch.Generator(device="cuda").manual_seed(rows)
    cache = (torch.randn(blocks, page, 1, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    table = torch.full((1, pages), -1, dtype=torch.int32, device="cuda")
    table[0, :used] = torch.randperm(blocks, device="cuda", generator=g)[:used].int()
    q = torch.randn(rows, 4, 128, device="cuda", generator=g).to(torch.bfloat16)
    return q, cache, table


def test_index_scores():
    """Decode rows' index scores against fp64: relu(q . key) summed over the heads, zero
    for the columns of unmapped pages, the same bits when repeated."""
    for rows in (1, 2, 3, 4, 5, 8, 16):
        q, cache, table = index_case(rows)
        columns, visible = table.shape[1] * cache.shape[1], 57 * cache.shape[1]
        assert qsa_sm75.takes_index(q, cache)
        out = qsa_sm75.index_scores(q, cache, table, torch.full((rows, columns), -7.0, device="cuda"))
        keys = cache[table[0].long().clamp(min=0)].reshape(-1, 128).double()
        want = torch.relu(q.double().reshape(-1, 128) @ keys.T).view(rows, 4, columns).sum(1)
        assert (out[:, :visible].double() - want[:, :visible]).abs().max() < 1e-4
        assert (out[:, visible:] == 0).all()
        assert torch.equal(out, qsa_sm75.index_scores(q, cache, table, torch.empty_like(out)))


def test_index_scores_visible():
    """With the rows' visible counts (a decode graph's logits are as wide as the longest
    context), the columns below the largest are the full scores, bit for bit, and the
    tiles past it are not written."""
    q, cache, table = index_case(3)
    columns = table.shape[1] * cache.shape[1]
    full = qsa_sm75.index_scores(q, cache, table, torch.empty((3, columns), device="cuda"))
    for most in (1, 16, 1000, 20000, columns):
        visible = torch.tensor([most - 2, most, most - 1], device="cuda").clamp(min=0).int()
        out = torch.full((3, columns), -7.0, device="cuda")
        qsa_sm75.index_scores(q, cache, table, out, visible)
        assert torch.equal(out[:, :most], full[:, :most])
        assert (out[:, -(-most // 16) * 16 :] == -7.0).all()


def test_index_scores_ragged_columns():
    """A logits width that is not a multiple of the kernel's 16 columns."""
    q, cache, table = index_case(4, pages=3, used=3, page=20, blocks=5)
    out = torch.full((4, 64), -7.0, device="cuda")
    qsa_sm75.index_scores(q, cache, table, out[:, :60])
    keys = cache[table[0].long()].reshape(-1, 128).double()
    want = torch.relu(q.double().reshape(-1, 128) @ keys.T).view(4, 4, 60).sum(1)
    assert (out[:, :60].double() - want).abs().max() < 1e-4
    assert (out[:, 60:] == -7.0).all()


def test_index_two_requests():
    """The index's Triton kernels, which serve two requests in a step (one request takes
    the library or fp16 products): the prefill scores against fp64, and on Turing neither
    kernel spills (2.3 and 2.1 KB a thread before: local memory the driver keeps for
    good, 140 MiB of the card)."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    def spills(kernel):
        return [c.n_spills for caches in kernel.device_caches.values() for c in caches[0].values()]

    g = torch.Generator(device="cuda").manual_seed(3)
    page, blocks, pages, rows = 544, 60, 20, (21, 9)
    cache = (torch.randn(blocks, page, 1, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    table = torch.stack([torch.randperm(blocks, device="cuda", generator=g)[:pages] for _ in rows]).int()
    q = torch.randn(sum(rows), 4, 128, device="cuda", generator=g).to(torch.bfloat16)
    starts = torch.tensor([0, rows[0], sum(rows)], dtype=torch.int32, device="cuda")
    columns = pages * page
    visible = torch.randint(1, columns + 1, (sum(rows),), device="cuda", generator=g).int()
    workspace = torch.empty(sum(rows) * columns, device="cuda")
    logits = qsa_indexer._prefill_logits(q, cache, table, starts, visible, workspace, max(rows), columns, 0, sum(rows))
    for row in range(sum(rows)):
        keys = cache[table[int(row >= rows[0])].long()].reshape(-1, 128).double()
        want = torch.relu(q[row].double() @ keys.T).sum(0)
        seen = visible[row].item()
        assert (logits[row, :seen].double() - want[:seen]).abs().max() < 1e-3
    assert spills(qsa_indexer._qsa_mqa_paged_prefill_kernel) and not any(spills(qsa_indexer._qsa_mqa_paged_prefill_kernel))
    decode = torch.randn(6, 4, 128, device="cuda", generator=g).to(torch.bfloat16)
    selected = torch.empty(6, 512, dtype=torch.int32, device="cuda")
    qsa_indexer.qsa_select_paged_decode(
        decode, cache, table, torch.full((6,), columns, dtype=torch.int32, device="cuda"), 2048, 4, 3, selected
    )
    assert spills(qsa_indexer._qsa_mqa_paged_uniform_kernel) and not any(spills(qsa_indexer._qsa_mqa_paged_uniform_kernel))


HEADS, KV_HEADS, D, PAGE, BLOCKS, TOPK, RATIO = 16, 2, 256, 64, 40, 512, 4
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def attention_case(rows, nvfp4, seed=0):
    """A paged cache of random keys and values in one request's shuffled blocks, as
    stored (K and V sides) and as the values the bytes stand for; queries at the end of
    the context plus a short one, an early one and a padding row."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    tokens = BLOCKS * PAGE
    table = torch.randperm(BLOCKS, device="cuda", generator=g).int()[None].contiguous()
    slots = (table[0].long()[:, None] * PAGE + torch.arange(PAGE, device="cuda")).reshape(-1)
    sides, values = [], []
    for scale in (1.0, 2.0):
        x = torch.randn(tokens, KV_HEADS, D, device="cuda", generator=g) * scale
        if nvfp4:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import _store_nvfp4_kernel

            rows_ = x.to(torch.bfloat16)
            side = torch.zeros(BLOCKS, PAGE, KV_HEADS, 144, dtype=torch.uint8, device="cuda")
            _store_nvfp4_kernel[(tokens, KV_HEADS)](
                side, slots, rows_, *side.stride()[:3], *rows_.stride(), BLOCKS, PAGE_SIZE=PAGE, HEAD_DIM=D
            )
            stored = side.reshape(-1, KV_HEADS, 144)[slots]
            codes = stored[..., :128].long()
            codes = torch.stack([codes & 15, codes >> 4], -1).flatten(-2)
            scales = stored[..., 128:].contiguous().view(torch.float8_e4m3fn).double().repeat_interleave(16, -1)
            magnitude = torch.tensor(E2M1, device="cuda", dtype=torch.float64)[codes & 7] * scales
            value = torch.where(codes >= 8, -magnitude, magnitude)
        else:
            stored = x.to(torch.float8_e4m3fn)
            side = torch.zeros(BLOCKS, PAGE, KV_HEADS, D, dtype=torch.uint8, device="cuda")
            side.view(-1, KV_HEADS, D)[slots] = stored.view(torch.uint8)
            value = stored.double()
        sides.append(side)
        values.append(value)
    q = torch.randn(rows, HEADS, D, device="cuda", generator=g)
    q = q.to(torch.bfloat16) if nvfp4 else q.to(torch.float8_e4m3fn)
    positions = torch.arange(rows, device="cuda") + tokens - rows - 5
    for row, position in ((1, 37), (2, 2), (3, -1)):
        if row < rows:
            positions[row] = position
    visible = (positions + 1).clamp(min=0) // RATIO
    indices = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        n = int(min(visible[r], TOPK))
        indices[r, :n] = torch.randperm(int(visible[r]), device="cuda", generator=g)[:n].int()
    gate = torch.randn(rows, HEADS, D, device="cuda", generator=g).to(torch.bfloat16)
    return q, sides, values, table, positions, indices, gate


def attention_reference(q, values, positions, indices, gate):
    """fp64 on the cache's values; the kernel rounds the attention's output to bf16
    before the gate, as the Triton kernel does."""
    out = torch.zeros(q.shape, dtype=torch.float64, device="cuda")
    group = HEADS // KV_HEADS
    for r in range(q.shape[0]):
        if positions[r] < 0:
            continue
        visible = int(positions[r] + 1) // RATIO
        blocks = indices[r, : min(visible, TOPK)].long()
        selected = (blocks[:, None] * RATIO + torch.arange(RATIO, device="cuda")).flatten()
        tokens = torch.cat([selected, torch.arange(visible * RATIO, int(positions[r]) + 1, device="cuda")])
        for h in range(KV_HEADS):
            heads = slice(h * group, (h + 1) * group)
            p = torch.softmax(q[r, heads].double() @ values[0][tokens, h].T * D**-0.5, -1)
            o = (p @ values[1][tokens, h]).float().to(torch.bfloat16).double()
            out[r, heads] = o * torch.sigmoid(gate[r, heads].double())
    return out


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("rows", [1, 2, 4, 13, 31, 64])
def test_sparse_attention(rows, nvfp4):
    """Prefill rows (one split) and decode rows (split over blocks and merged): within
    bf16 rounding of the fp64 attention, zero for a padding row. FP8 rows of every count
    run here: Triton's split-K ran rows under 32 with one warp, spilling 5 KB a thread
    (local memory the driver keeps for good)."""
    q, sides, values, table, positions, indices, gate = attention_case(rows, nvfp4)
    if not nvfp4:
        assert qsa_sm75.takes(q.view(torch.uint8), sides[0])
    out = torch.empty(rows, HEADS, D, dtype=torch.bfloat16, device="cuda")
    request = torch.zeros(rows, dtype=torch.int32, device="cuda")
    scales = (D**-0.5, 1.0) if nvfp4 else (D**-0.5 * 65536.0, 256.0)  # FP8 bytes read as value * 2^-8
    qsa_sm75.sparse_attention(
        q.view(torch.uint8) if not nvfp4 else q, *sides, indices, positions, table, request, out, gate,
        *scales, RATIO, nvfp4=nvfp4,
    )  # fmt: skip
    want = attention_reference(q, values, positions, indices, gate)
    live = positions >= 0
    error = (out.double() - want)[live].abs()
    assert not out.isnan().any()
    assert error.max() < 0.04 and error.mean() < 2e-3
    assert (out[~live] == 0).all()


def delta_rule_reference(q, k, w, u, g, h0, scale, checkpoint=None):
    """The chunks of the gated delta rule in fp64 -> (o, final state, state at `checkpoint`)."""
    tokens, heads = u.shape[:2]
    state, kept = h0.double(), None
    out = torch.empty(tokens, heads, 128, dtype=torch.float64, device=q.device)
    group = heads // q.shape[1]
    for start in range(0, tokens, 64):
        if checkpoint == start:
            kept = state.clone()
        chunk = slice(start, min(tokens, start + 64))
        w_c, u_c = (x[chunk].double().transpose(0, 1) for x in (w, u))
        q_c, k_c = (x[chunk].double().transpose(0, 1).repeat_interleave(group, 0) for x in (q, k))
        decay = g[chunk].double().t()
        v_new = u_c - w_c @ state.transpose(1, 2)
        within = torch.tril((q_c @ k_c.transpose(1, 2)) * torch.exp(decay[:, :, None] - decay[:, None, :]))
        out[chunk] = (((q_c @ state.transpose(1, 2)) * torch.exp(decay)[:, :, None] + within @ v_new) * scale).transpose(0, 1)
        to_last = torch.exp(decay[:, -1:] - decay)[:, :, None]
        state = state * torch.exp(decay[:, -1])[:, None, None] + (v_new * to_last).transpose(1, 2) @ k_c
    return out, state, kept


@pytest.mark.parametrize("tokens", [2048, 1000, 64, 37])
def test_delta_rule_chunks(tokens):
    """`gdn_fused_kernel` against fp64: a whole number of chunks, a short last one, a
    single one; the state it hands the prefix cache at a chunk boundary."""
    from vllm.turing import gdn_sm75

    torch.manual_seed(0)
    heads, key_heads, device = 32, 16, "cuda"
    q = torch.randn(1, tokens, key_heads, 128, device=device).to(torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(1, tokens, key_heads, 128, device=device), dim=-1).to(torch.bfloat16)
    w = (torch.randn(1, tokens, heads, 128, device=device) * 0.1).to(torch.bfloat16)
    u = torch.randn(1, tokens, heads, 128, device=device).to(torch.bfloat16)
    g = -torch.rand(1, tokens, heads, device=device) * 0.05
    for start in range(0, tokens, 64):
        g[0, start : start + 64] = g[0, start : start + 64].cumsum(0)
    h0 = torch.randn(1, heads, 128, 128, device=device) * 0.1
    at = 128 if tokens > 128 else None
    kept = torch.zeros_like(h0)
    offsets = torch.tensor([at or 0], dtype=torch.int32, device=device)
    assert gdn_sm75.takes(q, k, w, u, g, h0, None)  # every length: Triton's spill
    o, state = gdn_sm75.chunk_fused(
        q, k, w, u, g, h0, None, 1, 128**-0.5, torch.empty_like(u),
        kept if at else None, offsets if at else None,
    )  # fmt: skip
    want_o, want_state, want_kept = delta_rule_reference(q[0], k[0], w[0], u[0], g[0], h0[0], 128**-0.5, at)

    def error(got, want):
        return ((got.double() - want).norm() / want.norm()).item()

    # bf16 outputs: 2.9e-3 of rounding; the state is fp32, from fp16 products
    assert error(o[0], want_o) < 4e-3
    assert error(state[0], want_state) < 3e-3
    if at:
        assert error(kept[0], want_kept) < 3e-3


@pytest.mark.parametrize("tokens,ragged,beta_dtype", [(2048, False, "bfloat16"), (1000, True, "bfloat16"), (37, False, "float32")])
def test_delta_rule_preparation(tokens, ragged, beta_dtype):
    """`gdn_kkt_kernel` and `gdn_wu_kernel` against the Triton kernels they stand in for:
    k k^T to fp32 rounding, w and u to a bf16 tie; two sequences in one row; both types
    of beta (the reference rounds k beta to bf16 when beta is)."""
    from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
    from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
    from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd
    from vllm.turing import gdn_sm75

    torch.manual_seed(0)
    heads, key_heads, device = 32, 16, "cuda"
    k = torch.nn.functional.normalize(torch.randn(1, tokens, key_heads, 128, device=device), dim=-1).to(torch.bfloat16)
    v = torch.randn(1, tokens, heads, 128, device=device).to(torch.bfloat16)
    beta = torch.rand(1, tokens, heads, device=device).to(getattr(torch, beta_dtype))
    g = -torch.rand(1, tokens, heads, device=device) * 0.05
    ends = [0, 300, tokens] if ragged else [0, tokens]
    lengths = indices = None
    if ragged:
        lengths = torch.tensor(ends, device=device, dtype=torch.int32)
        indices = prepare_chunk_indices(lengths, 64)
    for first, end in zip(ends, ends[1:]):
        for start in range(first, end, 64):
            g[0, start : min(end, start + 64)] = g[0, start : min(end, start + 64)].cumsum(0)
    assert gdn_sm75.takes_prep(k, v, beta, g, lengths, indices)  # every length
    common = dict(cu_seqlens=lengths, chunk_indices=indices)
    want = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g, output_dtype=torch.float32, **common)
    got = gdn_sm75.kkt(k, beta, g, lengths, indices)
    assert (got - want).abs().max().item() < 1e-6
    solved = solve_tril(A=want, output_dtype=k.dtype, **common)
    want_w, want_u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=solved, g_cumsum=g, **common)
    w, u = gdn_sm75.recompute_w_u(k, v, beta, solved, g, lengths, indices)
    for ours, theirs in ((w, want_w), (u, want_u)):
        assert ((ours.double() - theirs.double()).norm() / theirs.double().norm()).item() < 1e-4
        assert (ours == theirs).float().mean().item() > 0.998


def test_compact(monkeypatch):
    """`vllm.turing.memory.compact`: weights written into parts of larger free blocks
    keep their values, shapes and strides, and the rest of those blocks goes back to
    the card (a transposed weight takes the host path), the staging buffer too."""
    from vllm.turing import memory

    monkeypatch.setenv("TURING_COMPACT", "1")
    torch.cuda.empty_cache()
    module = torch.nn.Module()
    module.t = torch.nn.Parameter(torch.randn(1024, 512, device="cuda").t(), requires_grad=False)
    blocks = [torch.empty(48 << 20, dtype=torch.uint8, device="cuda") for _ in range(4)]
    del blocks
    for i in range(4):  # 30 MiB in a block of 48; the last one moved goes through the buffer
        module.register_parameter(
            f"w{i}", torch.nn.Parameter(torch.randn(30 << 18, device="cuda"), requires_grad=False)
        )
    want = {name: (p.cpu(), p.stride()) for name, p in module.named_parameters()}
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    memory.compact(module)
    for name, p in module.named_parameters():
        assert p.is_cuda and p.stride() == want[name][1] and torch.equal(p.cpu(), want[name][0]), name
    assert torch.cuda.memory_reserved() <= before - (64 << 20)


def test_stream_from_host():
    """`vllm.turing.memory.stream_from_host`: the same outputs with the weights in host
    memory and none of them on the card between calls, also when the tower calls its
    blocks' `forward` past their hooks, as vLLM's compile decorator does."""
    from vllm.turing import memory

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.fc1, self.fc2 = torch.nn.LayerNorm(512), torch.nn.Linear(512, 1024), torch.nn.Linear(1024, 512)

        def forward(self, x):
            return x + self.fc2(torch.relu(self.fc1(self.norm(x))))

    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(3))

        def forward(self, x):
            for block in self.blocks:
                x = block.forward(x)
            return x

    torch.manual_seed(0)
    tower = Tower().cuda().half()
    x = torch.randn(64, 512, device="cuda", dtype=torch.half)
    with torch.inference_mode():
        want = tower(x)
    memory.stream_from_host(tower.blocks)
    weights = [w for b in tower.blocks for w in (b.fc1.weight, b.fc2.weight)]
    for _ in range(2):
        assert all(w.numel() == 0 for w in weights)
        with torch.inference_mode():
            assert torch.equal(tower(x), want)
    assert all(b.fc1.bias.numel() == 1024 and b.norm.weight.is_cuda for b in tower.blocks)


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_w8_split_k(rows):
    """`vllm.turing.linear_w8` at decode rows: the hyper-connection's 272 x 8192 split
    over blocks along K (the last block of a tile adds the others' sums in order), the
    8192 x 256 one on the tensor-core kernel. Each against an fp64 product of the int8
    weight, the split one against the unsplit kernel too, and the same bits again (the
    arrival counts are back at zero after a call)."""
    from vllm.turing import linear_w8

    for n, k in ((272, 8192), (8192, 256)):
        g = torch.Generator(device="cuda").manual_seed(n)
        q, scale = linear_w8.quantize_int8(torch.randn(n, k, device="cuda", generator=g).bfloat16() * 0.02)
        x = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
        want = x.double() @ linear_w8.dequantize_int8(q, scale).double().T
        split = linear_w8.split_buffers(n, k, x.device)
        assert (split is not None) == (n == 272) and linear_w8._tc_takes(x, q, rows)
        out = linear_w8.w8_matmul(x, q, scale, split)
        assert (out.double() - want).abs().max() <= 0.01 * want.abs().max()
        assert torch.equal(out, linear_w8.w8_matmul(x, q, scale, split))
        if split is not None:
            assert split[0] > 1 and not split[2].any()
            plain = linear_w8.w8_matmul(x, q, scale)
            assert (out.float() - plain.float()).abs().max() <= 1e-2 * plain.float().abs().max()


def test_delta_rule_update_strided():
    """The speculative decode's delta rule (FLA's fused sigmoid-gating update) reading q,
    k and v in the conv output's rows and b, a in the ba rows, writing into the caller's
    buffer: the same output and states, bit for bit, as from contiguous copies."""
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update as update,
    )

    g = torch.Generator(device="cuda").manual_seed(4)
    tokens, heads, vheads, dim = 3, 16, 32, 128
    width = (2 * heads + vheads) * dim
    rows = torch.randn(tokens, width + 4096, device="cuda", generator=g).bfloat16()  # + z
    ba = torch.randn(tokens, 2 * vheads, device="cuda", generator=g).bfloat16()
    q, k, v = rows[:, :width].split([heads * dim, heads * dim, vheads * dim], dim=-1)
    q, k, v = q.view(1, tokens, heads, dim), k.view(1, tokens, heads, dim), v.view(1, tokens, vheads, dim)
    b, a = ba.chunk(2, dim=-1)
    state = torch.randn(8, vheads, dim, dim, device="cuda", generator=g) * 0.1
    common = dict(
        A_log=torch.randn(vheads, device="cuda", generator=g), dt_bias=torch.randn(vheads, device="cuda", generator=g),
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
        ssm_state_indices=torch.tensor([[2, 5, 6]], dtype=torch.int32, device="cuda"),
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32, device="cuda"),
        inplace_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    want_state = state.clone()
    want, _ = update(a=a.contiguous(), b=b.contiguous(), q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), initial_state=want_state, **common)
    out = torch.empty(tokens, vheads, dim, device="cuda", dtype=torch.bfloat16)
    got, _ = update(a=a, b=b, q=q, k=k, v=v, initial_state=state, out=out, **common)
    assert got.data_ptr() == out.data_ptr() and torch.equal(out, want.squeeze(0)) and torch.equal(state, want_state)


def test_ple_disk_rows(tmp_path, monkeypatch):
    """The disk-offloaded n-gram table's per-step gather (`Qwen4ExpPLEDiskOffloadEmbedding`,
    its id arithmetic in numpy; the reads in C, `vllm.turing.memory.read_rows`, or in
    Python without the library): the file's bytes, in the ids' token and head order,
    repeated ids included, with the file's pages cached or not."""
    import types

    import numpy as np

    from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding as Disk

    row_bytes, shard_size, shards, base = 144, 1000, 3, 4096
    table = np.random.default_rng(0).integers(0, 256, (shards * shard_size, row_bytes), dtype=np.uint8)
    path = tmp_path / "shards.bin"
    path.write_bytes(bytes(base) + table.tobytes())
    fd = os.open(path, os.O_RDONLY)
    try:
        tokens, heads = 3, 16
        ids = torch.from_numpy(np.random.default_rng(1).integers(0, shards * shard_size, (tokens, heads)))
        ids[2, 5] = ids[0, 1]  # a repeated id
        host = torch.empty(tokens, heads, row_bytes, dtype=torch.uint8)
        fds = np.full(shards, fd, dtype=np.int64)
        bases = base + np.arange(shards, dtype=np.int64) * shard_size * row_bytes
        state = types.SimpleNamespace(
            _fds={str(path): fd}, _sources={"weight": (fds, bases)}, _shard_size=shard_size,
            org_vocab_size=shards * shard_size, _planes={"weight": (None, host)},
            _distinct_rows={"weight": torch.empty(tokens * heads, row_bytes, dtype=torch.uint8)},
        )
        state._read_rows = lambda *args: Disk._read_rows(state, *args)
        want = torch.from_numpy(table[ids.numpy()])
        from vllm.turing import memory

        for in_c in (True, False):
            if not in_c:
                monkeypatch.setattr(memory, "read_rows", lambda *args: False)
            for cold in (False, True):
                if cold:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                host.zero_()
                Disk._gather_host_rows(state, ids)
                assert torch.equal(host, want), (in_c, cold)
    finally:
        os.close(fd)


def test_ple_await_rows(monkeypatch):
    """The decode graph's wait for the n-gram rows (`vllm.turing.memory.await_rows`): the
    kernel holds the stream until the host raises the flag, from another thread after
    the launch, then copies the pinned rows and lowers the flag; replays of a captured
    wait read each step's new rows from the same host buffer; a flag never raised gives
    up after the timeout (-1, the device rows left as they were)."""
    import threading
    import time

    from vllm.turing import memory

    if not memory.can_await_rows():
        pytest.skip("library without hi_ple_await_rows")
    tokens, heads, row_bytes = 5, 16, 128
    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    host = torch.zeros(tokens, heads, row_bytes, dtype=torch.uint8, pin_memory=True)
    dev = torch.zeros(tokens, heads, row_bytes, dtype=torch.uint8, device="cuda")
    g = torch.Generator().manual_seed(3)

    def raise_later(rows, delay=0.02):
        def run():
            time.sleep(delay)
            host.copy_(rows)
            flag.fill_(1)

        thread = threading.Thread(target=run)
        thread.start()
        return thread

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        rows = torch.randint(0, 256, host.shape, dtype=torch.uint8, generator=g)
        thread = raise_later(rows)
        memory.await_rows(flag, host, dev)
        after = dev.sum(dtype=torch.int64)  # queued behind the wait
    stream.synchronize()
    thread.join()
    assert torch.equal(dev.cpu(), rows) and int(after) == int(rows.sum(dtype=torch.int64))
    assert int(flag[0]) == 0

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        memory.await_rows(flag, host, dev)
    for _ in range(3):
        rows = torch.randint(0, 256, host.shape, dtype=torch.uint8, generator=g)
        graph.replay()
        thread = raise_later(rows, delay=0.005)
        torch.cuda.synchronize()
        thread.join()
        assert torch.equal(dev.cpu(), rows) and int(flag[0]) == 0

    monkeypatch.setattr(memory, "AWAIT_TIMEOUT_NS", 5_000_000)
    before = dev.clone()
    host.fill_(7)
    memory.await_rows(flag, host, dev)
    torch.cuda.synchronize()
    assert int(flag[0]) == -1 and torch.equal(dev, before)


def test_draft_head_packed(tmp_path, monkeypatch):
    """The LM head with a drafter's frequent tokens first (`draft_head.head_order`): the
    INT8 rows are the same bits in either order, the head's logits come back in the
    vocabulary's order bit for bit, and a draft's logits are the full head's on the
    frequent tokens and on those fed to the drafter, -inf on tokens of no read tile."""
    import json
    import types

    from vllm.turing import draft_head, linear_w8

    vocab, k = 5000, 1024  # 8 groups: the 8 warps of the head and the masked kernel
    g = torch.Generator().manual_seed(11)
    frequent = torch.randperm(vocab, generator=g)[:700].tolist() + [vocab + 3]  # one past the head
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(frequent))
    monkeypatch.setenv("TURING_DRAFT_VOCAB", str(path))
    draft_head.head_order.cache_clear()
    draft_head._frequent.cache_clear()
    try:
        order = draft_head.head_order(vocab)
        kept = sorted(t for t in frequent if t < vocab)
        assert order[: len(kept)].tolist() == kept and sorted(order.tolist()) == list(range(vocab))
        assert order[len(kept) :].diff().gt(0).all()

        weight = (torch.randn(vocab, k, generator=g) * 0.02).to(torch.bfloat16).cuda()
        q0, s0 = linear_w8.quantize_int8(weight)
        q, s = linear_w8.quantize_int8(weight, order)
        assert torch.equal(q, q0[order.cuda()]) and torch.equal(s, s0[order.cuda()])
        position = torch.empty(vocab, dtype=torch.int32)
        position[order] = torch.arange(vocab, dtype=torch.int32)
        head = types.SimpleNamespace(w8_weight=q, w8_scale=s, w8_position=position.cuda(), w8_split=None)

        hidden = torch.randn(3, k, device="cuda", dtype=torch.bfloat16)
        full = linear_w8.w8_matmul(hidden, q0, s0)
        assert torch.equal(linear_w8.TuringW8LinearMethod.apply(None, head, hidden), full)

        drafter = draft_head.for_drafter(vocab)
        fed = torch.tensor([kept[0], order[-1].item(), order[-40].item()], device="cuda", dtype=torch.int32)
        drafter.observe(fed)
        assert drafter.takes(head, hidden[:1])
        out = drafter.logits(head, hidden[:1])
        read = torch.zeros(vocab, dtype=torch.bool)
        tiles = drafter.mask.cpu().bool()
        read[order] = tiles[torch.arange(vocab) // draft_head.TILE]
        assert read[kept].all() and read[fed.long().cpu()].all()
        assert int(drafter.mask.sum()) == -(-len(kept) // 16) + 2  # the packed tiles and two of fed tokens
        assert torch.equal(out[0, read.cuda()], full[0, read.cuda()])
        assert torch.isinf(out[0, ~read.cuda()]).all() and (out[0, ~read.cuda()] < 0).all()
    finally:
        draft_head.head_order.cache_clear()
        draft_head._frequent.cache_clear()


def test_prepare_e4m3_bytes():
    """The fused QSA prepare's FP8 store below sm_89 (`qsa_prepare._to_dst_dtype` into
    bytes): the E4M3 of the value rounded to bf16 and scaled, as the CUDA cache write
    makes it (nearest even, saturated at 448), over normals, subnormals, ties, signs and
    out-of-range values."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import _to_dst_dtype
    from vllm.triton_utils import tl, triton

    @triton.jit
    def store(x_ptr, out_ptr, scale, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(out_ptr + i, _to_dst_dtype(tl.load(x_ptr + i), out_ptr, scale))

    g = torch.Generator(device="cuda").manual_seed(7)
    grid = torch.arange(256, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).float()
    grid = grid[grid.isfinite()].unique()
    ties = (grid[1:] + grid[:-1]) / 2
    x = torch.cat([
        torch.randn(1 << 14, device="cuda", generator=g) * s for s in (1e-3, 0.05, 1.0, 30.0, 300.0)
    ] + [grid, ties, -ties, torch.tensor([0.0, -0.0, 460.0, -500.0, 1e4], device="cuda")])
    n = triton.next_power_of_2(x.numel())
    x = torch.nn.functional.pad(x, (0, n - x.numel()))
    for scale in (1.0, 0.37):
        out = torch.empty(n, dtype=torch.uint8, device="cuda")
        store[(1,)](x, out, scale, N=n)
        want = (x.bfloat16().float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        assert torch.equal(out, want), (out != want).sum()


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_hyper_connection_fused(rows):
    """A hyper-connection at decode in two launches (`vllm.turing.linear_w8`): the down
    projection with the silu in its epilogue, and the up projection with the gated mix,
    against the separate launches (`hi_sm75_w8_gemm`, `_hc_silu_kernel`,
    `_hc_gate_mix_kernel`). The products are the same bits; only the exponentials'
    rounding (CUDA's against Triton's) may move a bf16 value by one step."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu
    from vllm.turing import linear_w8

    g = torch.Generator(device="cuda").manual_seed(rows)
    hc, hidden, rank = 4, 2048, 256
    down, up = torch.nn.Module(), torch.nn.Module()
    for layer, (n, k) in ((down, (272, hc * hidden)), (up, (hc * hidden, rank))):
        layer.w8_weight, layer.w8_scale = linear_w8.quantize_int8(
            torch.randn(n, k, device="cuda", generator=g).bfloat16() * 0.02
        )
        layer.w8_split = linear_w8.split_buffers(n, k, torch.device("cuda"))
    xn = torch.randn(rows, hc * hidden, device="cuda", generator=g).bfloat16()

    plain = linear_w8.w8_matmul(xn, down.w8_weight, down.w8_scale, down.w8_split)
    want_low = hc_silu(plain[:, :rank], hc)
    fused = linear_w8.silu_product(down, xn, rank, hc)
    assert torch.equal(fused[:, rank:], plain[:, rank:])  # the injection, untouched
    low = fused[:, :rank]
    close(low, want_low)

    want = hc_gate_mix(xn, linear_w8.w8_matmul(want_low.contiguous(), up.w8_weight, up.w8_scale), hc, torch.bfloat16)
    got = linear_w8.hc_up_mix(up, want_low, xn, hc)
    close(got, want)
    # The fp16 copy Marlin's experts take is the bf16 result's cast, bit for bit.
    assert torch.equal(got.turing_fp16, got.to(torch.float16))
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_moe_turing_fp16

    assert marlin_moe_turing_fp16(got) is got.turing_fp16
    got.mul_(1)  # changed since: cast again
    assert marlin_moe_turing_fp16(got) is not got.turing_fp16
    # The strided low-rank view of the fused down product goes in without a copy.
    assert torch.equal(linear_w8.hc_up_mix(up, low, xn, hc), linear_w8.hc_up_mix(up, low.contiguous(), xn, hc))


def close(got, want):
    """bf16 outputs equal but for a few values one bf16 step apart."""
    diff = (got.float() - want.float()).abs()
    step = want.float().abs().clamp(min=1e-30) * 2.0**-7
    assert (diff <= step).all(), diff.max()
    assert (diff > 0).float().mean() < 0.02


def test_moe_sum_to_bf16():
    """The experts' top-k outputs summed and cast in one launch (`vllm.turing.moe_sum`):
    the same bits as `moe_sum` into fp16, then the copy into bf16."""
    import vllm._custom_ops as ops
    from vllm.turing import moe_sum

    g = torch.Generator(device="cuda").manual_seed(0)
    for tokens in (1, 3, 8, 37):
        x = (torch.randn(tokens, 8, 2048, device="cuda", generator=g) * 3).half()
        summed = torch.empty(tokens, 2048, device="cuda", dtype=torch.half)
        ops.moe_sum(x, summed)
        out = torch.empty(tokens, 2048, device="cuda", dtype=torch.bfloat16)
        assert moe_sum.takes(x, out)
        assert torch.equal(moe_sum.moe_sum_to_bf16(x, out), summed.bfloat16())


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_moe_routing(rows):
    """The router's top-k and Marlin's alignment at decode (`vllm.turing.moe_route`)
    against vLLM's CUDA ops: the same experts, source rows and padding marks, weights
    within float rounding (the softmax sums in another order); the same padded total,
    block experts and sentinel padding, each expert's pairs the same set."""
    import vllm._custom_ops as ops
    from vllm.turing import moe_route

    g = torch.Generator(device="cuda").manual_seed(rows)
    experts, topk = 256, 8
    for renormalize in (True, False):
        gating = (torch.randn(rows, experts, device="cuda", generator=g) * 2).bfloat16()
        padding = torch.zeros(rows, dtype=torch.bool, device="cuda")
        padding[-1] = rows > 1
        outs = []
        for impl in ("cuda", "triton"):
            w = torch.empty(rows, topk, device="cuda")
            ids = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
            src = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
            if impl == "cuda":
                ops.topk_softmax(w, ids, src, gating, renormalize, is_padding=padding)
            else:
                assert moe_route.topk_softmax_takes(gating, topk)
                moe_route.topk_softmax(w, ids, src, gating, renormalize, padding)
            outs.append((w, ids, src))
        (w0, i0, s0), (w1, i1, s1) = outs
        assert torch.equal(i0, i1) and torch.equal(s0, s1)
        torch.testing.assert_close(w1, w0, rtol=2e-6, atol=1e-7)

    ids = i0.masked_fill(padding[:, None], -1)  # as the router hands them on
    block = 8
    numel = ids.numel()
    padded = min(numel * block, numel + experts * (block - 1))
    results = []
    for impl in ("cuda", "triton"):
        sorted_ids = torch.full((padded,), -7, dtype=torch.int32, device="cuda")
        expert_ids = torch.full((-(-padded // block),), -7, dtype=torch.int32, device="cuda")
        total = torch.empty(1, dtype=torch.int32, device="cuda")
        if impl == "cuda":
            ops.moe_align_block_size(ids, experts, block, sorted_ids, expert_ids, total, None, None)
        else:
            assert moe_route.align_takes(ids, experts, block)
            moe_route.moe_align_block_size(ids, block, sorted_ids, expert_ids, total, experts)
        results.append((sorted_ids, expert_ids, total))
    (s0, e0, t0), (s1, e1, t1) = results
    assert torch.equal(t0, t1) and torch.equal(e0, e1)
    for b in range(int(t0) // block):
        seg = slice(b * block, (b + 1) * block)
        assert sorted(s0[seg].tolist()) == sorted(s1[seg].tolist())
    assert (s1[int(t0):] == numel).all() and (s0[int(t0):] == numel).all()


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_moe_routing_fused(rows):
    """The router's top-k with Marlin's alignment in the same launch (`topk_softmax(...,
    align=True)`: the last row's program aligns): the top-k's bits as the separate
    kernel's, and the alignment `moe_align_block_size` returns from the ids (no launch)
    the separate alignment's, launch after launch (the arrival count goes back to 0)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.turing import moe_route

    g = torch.Generator(device="cuda").manual_seed(100 + rows)
    experts, topk = 256, 8
    for step in range(4):
        gating = (torch.randn(rows, experts, device="cuda", generator=g) * 2).bfloat16()
        padding = torch.zeros(rows, dtype=torch.bool, device="cuda")
        padding[-1] = rows > 1 and step % 2 == 1
        outs = []
        for align in (False, True):
            w = torch.empty(rows, topk, device="cuda")
            ids = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
            src = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
            moe_route.topk_softmax(w, ids, src, gating, True, padding, align=align)
            outs.append((w, ids, src))
        (w0, i0, s0), (w1, i1, s1) = outs
        assert torch.equal(w0, w1) and torch.equal(i0, i1) and torch.equal(s0, s1)
        block = moe_route.marlin_block_size(rows, topk, experts)
        assert hasattr(i1, "turing_align") and not hasattr(i0, "turing_align")
        fused = moe_align_block_size(i1, block, experts, None, ignore_invalid_experts=True)
        assert all(a is b for a, b in zip(fused, i1.turing_align[2:]))
        alone = moe_align_block_size(i0, block, experts, None, ignore_invalid_experts=True)
        for a, b in zip(fused, alone):
            assert torch.equal(a, b)
        assert int(moe_route._ARRIVED[i1.device]) == 0
        i1.add_(0)  # changed since: aligned again, not taken from the router
        assert moe_align_block_size(i1, block, experts, None)[0] is not fused[0]

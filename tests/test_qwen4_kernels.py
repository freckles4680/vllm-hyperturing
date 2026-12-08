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


def test_index_scores_ragged_columns():
    """A logits width that is not a multiple of the kernel's 16 columns."""
    q, cache, table = index_case(4, pages=3, used=3, page=20, blocks=5)
    out = torch.full((4, 64), -7.0, device="cuda")
    qsa_sm75.index_scores(q, cache, table, out[:, :60])
    keys = cache[table[0].long()].reshape(-1, 128).double()
    want = torch.relu(q.double().reshape(-1, 128) @ keys.T).view(4, 4, 60).sum(1)
    assert (out[:, :60].double() - want).abs().max() < 1e-4
    assert (out[:, 60:] == -7.0).all()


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
@pytest.mark.parametrize("rows", [1, 2, 4, 64])
def test_sparse_attention(rows, nvfp4):
    """Prefill rows (one split) and decode rows (split over blocks and merged): within
    bf16 rounding of the fp64 attention, zero for a padding row."""
    q, sides, values, table, positions, indices, gate = attention_case(rows, nvfp4)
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
    assert gdn_sm75.takes(q, k, w, u, g, h0, None, min_tokens=1)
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
    assert gdn_sm75.takes_prep(k, v, beta, g, lengths, indices, min_tokens=1)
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

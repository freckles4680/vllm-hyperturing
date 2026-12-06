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

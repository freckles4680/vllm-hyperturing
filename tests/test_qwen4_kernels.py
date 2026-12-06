"""Qwen4's Turing kernels (kernels/sm75/qsa_attention.cu) through the stack's bindings.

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

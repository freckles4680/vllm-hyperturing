"""GPTQ (INT4, group 128, asymmetric) of the routed experts of Qwen4-35B-A3B's MTP drafter.

transformers' reference model has no drafter to run, so the experts' inputs come from
the port itself: a server with `TURING_CAPTURE_MTP=<dir>` writes them at every prefill
step (the drafter reads the target's last hidden states and the next token: what its
first drafted token sees), and the calibration sequences are sent to it as token ids:

    TURING_CAPTURE_MTP=$PWD/data/qwen4-mtp-capture stacks/qwen4/serve.sh   # PORT=..., then
    venv-qwen4/bin/python prepare/qwen4_mtp_gptq.py send data/qwen4-calib/calib.json --tokens 300000
    # stop the server
    venv-qwen4/bin/python prepare/qwen4_mtp_gptq.py calibrate models/Qwen4-35B-A3B-FP8 \
        data/qwen4-mtp-capture data/Qwen4-35B-A3B-INT4

`calibrate` routes the captured rows with the drafter's own gate, runs
`qwen4_gptq.quantize_layer` (gate_up on the inputs, down on what the quantized gate_up
gives it), prints the experts' output error on the last tenth of the rows (held out)
for rounding to nearest and for GPTQ, and rewrites the experts in
<packed dir>/model-mtp.safetensors (the old file is kept as rtn/model-mtp.safetensors: in
the packed directory itself vLLM would load it too, before or after the new one).
A drafter's errors cost acceptance, never answers: measure it with
stacks/qwen4/decode_bench.py before and after.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
import int4_awq  # noqa: E402
from qwen4_gptq import experts_out, quantize_layer, round_to_nearest  # noqa: E402
from qwen4_pack import awq_tensors  # noqa: E402
from qwen4_stream import Checkpoint, text_config  # noqa: E402

PREFIX = "mtp.layers.0.mlp."
CHUNK = 16384


def send(calib, port, tokens, model="qwen4"):
    """The calibration sequences as prompts of one new token, until `tokens` are sent."""
    sent = 0
    for sequence in json.loads(Path(calib).read_text())["sequences"]:
        body = json.dumps({"model": model, "prompt": sequence, "max_tokens": 1, "temperature": 0}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions", body, {"Content-Type": "application/json"}
        )
        urllib.request.urlopen(request, timeout=600).read()
        sent += len(sequence)
        if sent >= tokens:
            break
    print(f"{sent} tokens sent")


def captured(capture_dir):
    """Every captured row, bf16 on the host."""
    files = sorted(Path(capture_dir).glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"{capture_dir}: no captures")
    return torch.cat([torch.load(file) for file in files])


def router(gate, top_k, normalize):
    def route(x):
        top, ids = torch.topk(torch.softmax(x @ gate.T, dim=-1), top_k, dim=-1)
        return ids, top / top.sum(-1, keepdim=True) if normalize else top

    return route


def calibrate(model_dir, capture_dir, packed_dir, device="cuda"):
    checkpoint, config = Checkpoint(model_dir), text_config(model_dir)
    route = router(
        checkpoint.matrix(PREFIX + "gate.weight", device).float(), config.num_experts_per_tok, config.norm_topk_prob
    )

    def experts(*parts):
        return torch.stack(
            [
                torch.cat([checkpoint.matrix(f"{PREFIX}experts.{e}.{part}_proj.weight", device) for part in parts])
                for e in range(config.num_experts)
            ]
        ).float()

    gate_up, down = experts("gate", "up"), experts("down")
    rows = captured(capture_dir)
    held_out = len(rows) - len(rows) // 10
    print(f"{len(rows)} rows, the last {len(rows) - held_out} held out")

    def chunks(start=0, end=held_out):
        for at in range(start, end, CHUNK):
            x = rows[at : min(end, at + CHUNK)].to(device, torch.float32)
            yield (x, *route(x))

    c13, c2, count = quantize_layer(chunks, gate_up, down)
    print(f"rows per expert: {count.min().item()} to {count.max().item()}, median {count.median().item()}")

    def error(codes13, codes2):
        """Of the routed experts' output on the held-out rows, relative to its norm."""
        q13, q2 = int4_awq.dequantize(*codes13), int4_awq.dequantize(*codes2)
        difference = norm = 0.0
        for x, ids, gamma in chunks(held_out, len(rows)):
            want = experts_out(x, ids, gamma, gate_up, down)
            difference += (experts_out(x, ids, gamma, q13, q2) - want).square().sum().item()
            norm += want.square().sum().item()
        return (difference / norm) ** 0.5

    print(f"held-out output error: rounded to nearest {error(round_to_nearest(gate_up), round_to_nearest(down)):.4f}")
    print(f"                       GPTQ               {error(c13, c2):.4f}")

    packed = Path(packed_dir) / "model-mtp.safetensors"
    kept = packed.parent / "rtn" / packed.name
    tensors = load_file(packed)
    if not kept.exists():
        kept.parent.mkdir(exist_ok=True)
        packed.rename(kept)
    codes = {"gate_up_proj": c13, "down_proj": c2}
    new = awq_tensors(PREFIX + "experts.", {name: tuple(t.cpu() for t in parts) for name, parts in codes.items()})
    assert set(new) <= set(tensors) and all(new[name].shape == tensors[name].shape for name in new)
    save_file(tensors | new, packed)
    print(f"wrote {packed} (before: {kept})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sender = commands.add_parser("send")
    sender.add_argument("calib")
    sender.add_argument("--port", type=int, default=8080)
    sender.add_argument("--tokens", type=int, default=300000)
    calibrator = commands.add_parser("calibrate")
    calibrator.add_argument("model_dir")
    calibrator.add_argument("capture_dir")
    calibrator.add_argument("packed_dir")
    calibrator.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command == "send":
        send(args.calib, args.port, args.tokens)
    else:
        with torch.no_grad():
            calibrate(args.model_dir, args.capture_dir, args.packed_dir, args.device)


if __name__ == "__main__":
    main()

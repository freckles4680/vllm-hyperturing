"""Qwen4-35B-A3B with INT4 routed experts, as a checkpoint upstream vLLM loads.

The released FP8 checkpoint keeps only the routed experts (and the n-gram table) in FP8;
everything else is bf16. vLLM builds the experts' parameters at the checkpoint's size
before anything is quantized, so that checkpoint boots on no 22 GB card. This writes one
whose experts are the INT4 ones of `prepare/qwen4_gptq.py`, in AutoAWQ's layout
(`prepare/int4_awq.py`), which vLLM's own AWQ method runs on Marlin:

    venv-qwen4/bin/python prepare/qwen4_pack.py models/Qwen4-35B-A3B-FP8 data/qwen4-int4 \
        models/Qwen4-35B-A3B-INT4          # --rtn instead of the layer directory: rounding

    <layer>.mlp.experts.<e>.{gate,up,down}_proj.{qweight,qzeros,scales}

What it leaves as it is: every other tensor (bf16), copied; the n-gram table, FP8, whose
files are linked where a file holds nothing else (`ple_embedding_dtype` in the config
tells vLLM its format, which the AWQ quantization entry cannot). The MTP drafter
(`mtp.*`) goes to model-mtp.safetensors, its experts rounded to nearest.

config.json gets `quantization_config` (awq, 4 bits, group 128, zero points) with every
module but the routed experts in `modules_to_not_convert`.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
import int4_awq  # noqa: E402
from qwen4_stream import PREFIX, Checkpoint, Stream  # noqa: E402

TORCH = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "I64": torch.int64}
# Substrings of the modules that keep the checkpoint's own format.
NOT_EXPERTS = [
    "linear_attn", "self_attn", ".ple", "hyper_connection", "shared_expert", "mlp.gate",
    "lm_head", "embed_tokens", "visual", "fc_embedding", "fc_hidden",
]  # fmt: skip
PART = 2 << 30  # bytes per output file of copied tensors


def is_table(name):
    return ".shard_" in name or name.endswith("ngram_embedding.weight_scale")


def is_expert(name):
    return ".mlp.experts." in name


def stored(checkpoint, name):
    """A tensor exactly as the checkpoint holds it."""
    array, dtype = checkpoint.raw(name)
    return torch.from_numpy(np.array(array)).view(TORCH[dtype])


def awq_tensors(prefix, codes):
    """{name: tensor} of one layer's experts from (codes, zeros, scales) per matrix."""
    out = {}
    gate_up, down = codes["gate_up_proj"], codes["down_proj"]
    half = gate_up[0].shape[1] // 2
    parts = {
        "gate_proj": tuple(t[:, :half] for t in gate_up),
        "up_proj": tuple(t[:, half:] for t in gate_up),
        "down_proj": down,
    }
    for name, (q, z, s) in parts.items():
        qweight, scales, qzeros = int4_awq.to_awq_layout(q, z, s)
        for expert in range(len(q)):
            base = f"{prefix}{expert}.{name}."
            out[base + "qweight"] = qweight[expert].contiguous()
            out[base + "scales"] = scales[expert].contiguous()
            out[base + "qzeros"] = qzeros[expert].contiguous()
    return out


def drafter(checkpoint, device="cpu"):
    """{name: tensor} of the MTP drafter (`mtp.*`): its bf16 tensors as they are, its
    experts rounded to nearest (not calibrated: the reference model has no drafter to
    run them in, and a drafter's errors cost acceptance, not answers)."""
    from qwen4_gptq import round_to_nearest

    out, experts = {}, {}
    for name in checkpoint.entries:
        if not name.startswith("mtp.") or name.endswith("_scale_inv"):
            continue
        if is_expert(name):
            prefix, _, rest = name.partition(".mlp.experts.")
            expert, matrix, _ = rest.split(".")
            experts.setdefault(prefix + ".mlp.experts.", {}).setdefault(matrix, {})[int(expert)] = name
        else:
            out[name] = stored(checkpoint, name)
    for prefix, parts in experts.items():
        stack = {m: torch.stack([checkpoint.matrix(parts[m][e], device) for e in sorted(parts[m])]) for m in parts}
        codes = {
            "gate_up_proj": round_to_nearest(torch.cat([stack["gate_proj"], stack["up_proj"]], dim=1)),
            "down_proj": round_to_nearest(stack["down_proj"]),
        }
        out |= awq_tensors(prefix, {name: tuple(t.cpu() for t in parts) for name, parts in codes.items()})
    return out


def pack(model_dir, layers_dir, out_dir, rtn=False, device="cpu", only_drafter=False):
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(model_dir)
    stream = Stream(model_dir, device) if rtn else None

    mtp = drafter(checkpoint, device)
    if mtp:
        save_file(mtp, out_dir / "model-mtp.safetensors")
    by_file = {}
    for name, (data, _) in ({} if only_drafter else checkpoint.entries).items():
        by_file.setdefault(Path(data.filename).name, []).append(name)
    rest, size, part = {}, 0, 0

    def flush():
        nonlocal rest, size, part
        if rest:
            save_file(rest, out_dir / f"model-rest-{part:02d}.safetensors")
            rest, size, part = {}, 0, part + 1

    for file, names in sorted(by_file.items()):
        if all(is_table(name) for name in names):
            target = out_dir / f"model-table-{file}"
            target.unlink(missing_ok=True)
            # relative: the packed checkpoint and the original move together (a repository
            # moved or renamed kept absolute links into its old place)
            target.symlink_to(os.path.relpath((model_dir / file).resolve(), out_dir.resolve()))
            continue
        for name in names:
            if is_expert(name) or name.startswith("mtp.") or name.endswith("_scale_inv"):
                continue
            rest[name] = stored(checkpoint, name)
            size += rest[name].numel() * rest[name].element_size()
            if size >= PART:
                flush()
    flush()

    config = json.loads((model_dir / "config.json").read_text())
    text = config.get("text_config", config)
    prefix = PREFIX if PREFIX + "embed_tokens.weight" in checkpoint else "model."
    for index in range(0 if only_drafter else text["num_hidden_layers"]):
        if rtn:
            from qwen4_gptq import round_to_nearest

            codes = {
                name: tuple(t.cpu() for t in round_to_nearest(stream.expert_weights(index, name)))
                for name in ("gate_up_proj", "down_proj")
            }
        else:
            codes = torch.load(Path(layers_dir) / f"layer_{index:02d}.pt")
        tensors = awq_tensors(f"{prefix}layers.{index}.mlp.experts.", codes)
        save_file(tensors, out_dir / f"model-experts-{index:02d}.safetensors")
        print(f"layer {index:2d}", end="\r", file=sys.stderr, flush=True)

    config["quantization_config"] = {
        "quant_method": "awq", "bits": 4, "group_size": int4_awq.GROUP, "zero_point": True,
        "version": "gemm", "modules_to_not_convert": NOT_EXPERTS,
    }  # fmt: skip
    if any(is_table(name) and checkpoint.entries[name][1]["dtype"] == "F8_E4M3" for name in checkpoint.entries):
        text["ple_embedding_dtype"] = "float8_e4m3fn"
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    for path in model_dir.iterdir():  # the tokenizer and the rest of the small files
        # Not the index either: it names the source's files, and vLLM then looks for them.
        if path.suffix != ".safetensors" and path.name not in ("config.json", ".cache", "model.safetensors.index.json"):
            target = out_dir / path.name
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copy2(path, target)
    total = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    print(f"{out_dir}: {total / 2**30:.1f} GiB of tensors (the table's files are links)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("layers_dir", nargs="?", help="prepare/qwen4_gptq.py calibrate's output")
    parser.add_argument("out_dir")
    parser.add_argument("--rtn", action="store_true", help="round the checkpoint's experts to nearest instead")
    parser.add_argument("--device", default="cpu", help="where the rounding runs (--rtn, the drafter)")
    parser.add_argument("--only-drafter", action="store_true", help="add model-mtp.safetensors to a packed dir")
    args = parser.parse_args(argv)
    if bool(args.layers_dir) == args.rtn:
        parser.error("give the layer directory or --rtn")
    pack(args.model_dir, args.layers_dir, args.out_dir, args.rtn, args.device, args.only_drafter)


if __name__ == "__main__":
    main()

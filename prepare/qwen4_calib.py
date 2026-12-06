"""Token sequences for calibrating and scoring Qwen4-35B-A3B's INT4 experts.

Chat transcripts are rendered with the checkpoint's own chat template
(tokenizer-compat/) and tokenized; the calibration and the held-out evaluation set go
to two JSON files, {"sequences": [[token ids], ...], "sources": [...]}.

    venv/bin/python prepare/qwen4_calib.py models/Qwen4-35B-A3B-FP8 data/qwen4-calib \
        [--jsonl more.jsonl ...] [--tokens 1000000] [--eval 40] [--max-len 4096]

(venv/, not venv-qwen4/: the chat source is a parquet file and only venv/ has pyarrow.)

Sources, the public ones of Inkling's calibration (prepare/build_calib.py) that are text
and on this machine; each gets the same share of the tokens, as far as it has them:
    hermes     bench/quality-data/hermes-function-calling-v1 (tool calls), without the
               records bench/quality_battery.py asks: a benchmark's items must not be
               what the experts were fitted on
    magicoder  data/calib-src/magicoder/*.jsonl (code: instruction, response)
    ultrachat  data/calib-src/ultrachat/data/*.parquet (multi-turn chat)
    --jsonl    one transcript per line, {"messages": [...], "tools": [...] | null}
               (prepare/build_calib.py's format), any number of files

The answers are whatever the transcripts hold, teacher-forced: nothing is generated
here (the original checkpoint does not fit this card). Scores count only the tokens of
the assistant's turns (`answer_masks`).
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/calib-src"
HERMES = ROOT / "bench/quality-data/hermes-function-calling-v1/func-calling-singleturn.json"
TOOLS_RE = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
SEED = 20261205


def battery_step():
    """Every how many Hermes records bench/quality_battery.py takes one."""
    match = re.search(r"^HERMES_STEP, HERMES_SKIP = (\d+)", (ROOT / "bench/quality_battery.py").read_text(), re.M)
    return int(match.group(1))


def hermes_records():
    step = battery_step()
    for index, example in enumerate(json.loads(HERMES.read_text())):
        if index % step == 0:
            continue
        turns = example["conversations"]
        tools = TOOLS_RE.search(turns[0]["value"])
        try:
            tools = json.loads(tools.group(1))
            calls = [json.loads(call) for call in CALL_RE.findall(turns[-1]["value"])]
        except (AttributeError, json.JSONDecodeError):
            continue
        if not calls or not all(isinstance(call, dict) and "name" in call for call in calls):
            continue
        user = next(turn["value"] for turn in turns if turn["from"] == "human")
        calls = [
            {"type": "function", "function": {"name": call["name"], "arguments": call.get("arguments", {})}}
            for call in calls
        ]
        yield {
            "source": "hermes",
            "tools": tools,
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": "", "tool_calls": calls},
            ],
        }


def magicoder_records():
    for path in sorted(SRC.glob("magicoder/*.jsonl")):
        for line in path.read_text().splitlines():
            example = json.loads(line)
            yield {
                "source": "magicoder",
                "messages": [
                    {"role": "user", "content": example["instruction"]},
                    {"role": "assistant", "content": example["response"]},
                ],
            }


def ultrachat_records():
    files = sorted(SRC.glob("ultrachat/data/*.parquet"))
    if files:
        import pyarrow.parquet as pq
    for path in files:
        for messages in pq.read_table(path, columns=["messages"]).column("messages").to_pylist():
            yield {"source": "ultrachat", "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}


def jsonl_records(path):
    for line in Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            record.setdefault("source", Path(path).stem)
            yield record


def tokenizer(model_dir):
    from transformers import PreTrainedTokenizerFast

    sys.path.insert(0, str(Path(__file__).parent))
    from qwen4_stream import tokenizer_file

    path = tokenizer_file(model_dir)
    return PreTrainedTokenizerFast(
        tokenizer_file=str(path), chat_template=(path.parent / "chat_template.jinja").read_text()
    )


def answer_masks(model_dir, sequences):
    """Per sequence, a list of bools: the model is asked for this token (an assistant
    turn's content and its closing <|im_end|>). The checkpoint was not trained to
    predict the rest of a transcript: on system, user and tool turns its next-token
    loss is about 6 nats against under 1 on its own turns, and what it predicts there
    (often <|endoftext|>) moves with any rounding, so scores count only these tokens.
    A sequence without chat markup (plain text) counts whole, as does every sequence
    of a model directory without a tokenizer (the tests' random models).
    """
    try:
        encode = tokenizer(model_dir)
    except FileNotFoundError:
        return [[True] * len(ids) for ids in sequences]
    start, end = (encode.convert_tokens_to_ids(name) for name in ("<|im_start|>", "<|im_end|>"))
    header = [start, *encode("assistant\n", add_special_tokens=False)["input_ids"]]
    masks = []
    for ids in sequences:
        if start not in ids:
            masks.append([True] * len(ids))
            continue
        mask, inside = [False] * len(ids), False
        for position, token in enumerate(ids):
            if token == start:
                inside = False
            mask[position] = inside
            if token == end:
                inside = False
            if ids[position + 1 - len(header) : position + 1] == header:
                inside = True
        masks.append(mask)
    return masks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--jsonl", action="append", default=[])
    parser.add_argument("--no-builtin", action="store_true", help="only the --jsonl files")
    parser.add_argument("--tokens", type=int, default=1_000_000, help="calibration tokens")
    parser.add_argument("--eval", type=int, default=40, help="held-out sequences")
    parser.add_argument("--max-len", type=int, default=4096)
    args = parser.parse_args(argv)

    sources, done = {}, {}
    builtin = [] if args.no_builtin else [hermes_records(), magicoder_records(), ultrachat_records()]
    for record in (r for group in [*builtin, *map(jsonl_records, args.jsonl)] for r in group):
        sources.setdefault(record["source"], []).append(record)
    rng = random.Random(SEED)
    for records in sources.values():
        rng.shuffle(records)
    encode = tokenizer(args.model_dir)

    def sequences(records):
        for record in records:
            try:
                text = encode.apply_chat_template(record["messages"], tools=record.get("tools"), tokenize=False)
            except Exception as error:  # a transcript the template refuses
                print(f"skipped a {record['source']} transcript: {error}", file=sys.stderr)
                continue
            yield encode(text, add_special_tokens=False)["input_ids"][: args.max_len]

    # Evaluation first, a sequence of each source in turn; then calibration, always from
    # the source that has given the fewest tokens so far.
    streams = {name: sequences(records) for name, records in sources.items()}
    sets = {"eval": ([], []), "calib": ([], [])}
    while len(sets["eval"][0]) < args.eval and streams:
        for name in list(streams):
            ids = next(streams[name], None)
            if ids is None:
                del streams[name]
            elif len(sets["eval"][0]) < args.eval:
                sets["eval"][0].append(ids)
                sets["eval"][1].append(name)
    given = dict.fromkeys(streams, 0)
    while given and sum(given.values()) + sum(done.values()) < args.tokens:
        name = min(given, key=given.get)
        ids = next(streams[name], None)
        if ids is None:
            done[name] = given.pop(name)
            continue
        given[name] += len(ids)
        sets["calib"][0].append(ids)
        sets["calib"][1].append(name)
    done.update(given)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (sequences, sources) in sets.items():
        (out / f"{name}.json").write_text(json.dumps({"sequences": sequences, "sources": sources}))
        count = sum(map(len, sequences))
        print(f"{name}: {len(sequences)} sequences, {count:,} tokens -> {out / (name + '.json')}")
    print("calibration tokens per source:", ", ".join(f"{name} {count:,}" for name, count in done.items()))


if __name__ == "__main__":
    main()

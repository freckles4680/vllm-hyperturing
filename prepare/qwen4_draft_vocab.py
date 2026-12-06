"""The frequent tokens a Qwen4 drafter reads the LM head for (TURING_DRAFT_VOCAB).

    venv/bin/python prepare/qwen4_draft_vocab.py data/qwen4-calib-mix/calib.json \
        data/Qwen4-35B-A3B-INT4/draft_vocab.json [--tiles 4096] [--eval data/qwen4-calib-mix/eval.json]

The server's drafter scores the head 16 rows (a tile) at a time and skips the tiles with
no token of this list or of the request (vllm/turing/draft_head.py in the Qwen4 stack):
`--tiles` of the vocabulary's 15,520, the ones the calibration text uses most. A token
outside them is a rejected draft, so the list should cover the language served: build it
from text like the server's.
"""

import argparse
import collections
import json

TILE = 16


def sequences(path: str) -> list[list[int]]:
    data = json.load(open(path))
    return [s["ids"] if isinstance(s, dict) else s for s in data["sequences"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("calib")
    parser.add_argument("out")
    parser.add_argument("--tiles", type=int, default=4096)
    parser.add_argument("--eval", help="held-out sequences to report coverage on")
    args = parser.parse_args()

    tokens = collections.Counter(t for s in sequences(args.calib) for t in s)
    tiles = collections.Counter()
    for token, count in tokens.items():
        tiles[token // TILE] += count
    kept = {tile for tile, _ in tiles.most_common(args.tiles)}
    chosen = sorted(t for t in tokens if t // TILE in kept)
    json.dump(chosen, open(args.out, "w"))
    total = sum(tokens.values())
    covered = sum(c for t, c in tokens.items() if t // TILE in kept)
    print(f"{len(chosen)} tokens in {len(kept)} tiles: {100 * covered / total:.2f}% of the calibration tokens")
    if args.eval:
        held = [t for s in sequences(args.eval) for t in s]
        print(f"held out: {100 * sum(t // TILE in kept for t in held) / len(held):.2f}% of {len(held)} tokens")


if __name__ == "__main__":
    main()

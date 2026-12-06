"""A check of sampled output against a running server: token id 0 where it cannot be.

    venv/bin/python evals/sampling_check.py [--port 8080] [--temperature 0.6] [--passes 2]
                                            [--reasoning-effort 0.1|low] [--jobs 6]

Greedy checks (bench/quality_battery.py, the KL scripts) never run the rejection sampler's
residual path, so a bug there passes them all: the lookup drafts' point-mass race did
(NOTES.md, "Gotchas met"). Its mark was `!`, token id 0, the argmax of a distribution that
is -inf everywhere, in places Python never has one (`in_quotes! = False`).

The code prompts of evals/agentic_tasks.py are answered `passes` times at a temperature
above 0, and every `!` that is not `!=`, a conversion in an f-string (`{x!r}`) or inside
a string literal is counted. Any stray `!` is a failure (exit 1): the count was 10 of 64
answers with the bug and 0 of 192 without. Run it with each drafter, and after any change
to drafting, verification or sampling.
"""

import argparse
import io
import json
import sys
import tokenize
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentic_bench as B  # noqa: E402
import agentic_tasks as T  # noqa: E402


def stray_bangs(code):
    """`!` tokens of Python source that are no operator: a list of (line, text)."""
    out = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
        for i, tok in enumerate(toks):
            if tok.string != "!" or tok.type not in (tokenize.OP, tokenize.ERRORTOKEN):
                continue
            # A conversion inside an f-string replacement field: {x!r}, {x!s:>8}.
            after = [t.string for t in toks[i + 1 : i + 3]]
            if len(after) == 2 and after[0] in ("r", "s", "a") and after[1] in ("}", ":"):
                continue
            out.append((tok.start[0], tok.line.strip()))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Unterminated or mangled source: fall back to the lines themselves.
        for number, line in enumerate(code.splitlines(), 1):
            bare = line.replace("!=", "").split("#")[0]
            if "!" in bare and "'" not in bare and '"' not in bare:
                out.append((number, line.strip()))
    return out


def one(args, task):
    prompt = ("Write Python 3 for the following. Reply with one ```python code block holding "
              "the complete definition (standard library only, no tests, no example calls)."
              "\n\n" + task[1])
    body = {"model": "inkling-2-mini", "temperature": args.temperature, "max_tokens": 3000,
            "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.load(r)
    code = B.extract_code(out["choices"][0]["message"].get("content"))
    return task[0], out["usage"]["completion_tokens"], stray_bangs(code)


def selftest():
    assert stray_bangs("if a != b:\n    print(f'{a!r}', 'hi!')\n") == []
    assert [n for n, _ in stray_bangs("in_quotes! = False\nwhile i! < n:\n    pass\n")] == [1, 2]
    assert stray_bangs("x = 'unterminated\nreturn! 3\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--reasoning-effort", default=0.1,
                    type=lambda v: float(v) if v.replace(".", "", 1).isdigit() else v,
                    help="a number (Inkling's chat template) or a level such as low (Qwen4's)")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    selftest()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda t: one(args, t), T.CODE * args.passes))
    bad = [r for r in results if r[2]]
    print(f"temperature {args.temperature}: {len(results)} answers, "
          f"{sum(r[1] for r in results)} tokens; stray '!' in {len(bad)} answers")
    for name, _, hits in bad:
        print(f"    {name}: line {hits[0][0]}: {hits[0][1][:80]!r}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

#!/bin/bash
# evals/agentic_bench.py on its own server with start.sh's defaults (not the .env): code,
# tool calls, multi-turn tool use and repository fixes.
#
#   evals/agentic_bench.sh <name> [suites]            # GPU must be free; JOBS=6
#   SPEC=dflash2 evals/agentic_bench.sh dflash2       # any start.sh variable goes through
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/server-lib.sh
name=${1:?usage: evals/agentic_bench.sh <name> [suites]}; shift
PORT=${PORT:-18030}
venv/bin/python evals/agentic_bench.py selfcheck || exit 1
log=.local/agentic-$name.log
start_server "$PORT" "$log" PORT=$PORT MAX_LEN=${MAX_LEN:-32768} KV_OFFLOAD_GB=0 WARMUP=0 ENV_FILE= ./start.sh
if wait_health "$PORT"; then
	venv/bin/python evals/agentic_bench.py run "$@" --port "$PORT" --jobs "${JOBS:-6}" --label "$name"
else
	echo "server failed: $log"; tail -5 "$log"
fi
stop_server
grep -ho "Speculation:.*\|HyperInkling: sm75.*" "$log" | sort -u

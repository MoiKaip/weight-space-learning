#!/usr/bin/env bash
# Shared helpers for the study runners in scripts/. Every runner sources this file and then
# calls `step` once per run, in order. Runs are strictly sequential: two jobs sharing one GPU
# corrupt each other's timings (and, on a 6 GB card, can crash).
#
# Environment
#   PYTHON      interpreter with the requirements installed (default: python)
#   WS_RESULTS  where run records go. Default: <repo>/results_repro, so the committed record in
#               results/ is never modified by a reproduction. Set WS_RESULTS=<repo>/results to
#               append to it instead.
#   WS_WORK     heavy outputs: zoos, generators, generated weights (default: <repo>/work)
#   WS_DATA     datasets (default: <repo>/data; run scripts/download_data.py first)
#   WS_SMOKE=1  tiny step counts where a study supports it; outputs go to results_smoke/ and work/_smoke/
#   FORCE=1     re-run steps that already finished. Without it a finished step is skipped, so an
#               interrupted queue can simply be started again.
#
# Each step writes   <results>/<study>/log_<name>.txt   (the full console output)
# and appends to     <results>/<study>/status.txt        (start / finish times and exit codes).
# Run records (experiments.jsonl and friends) are written by the Python code itself.

set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
PY="${PYTHON:-python}"
export WS_RESULTS="${WS_RESULTS:-$REPO/results_repro}"
export WS_WORK="${WS_WORK:-$REPO/work}"
if [ -n "${WS_SMOKE:-}" ]; then
  RES_ROOT="$REPO/results_smoke"; WORK_ROOT="$WS_WORK/_smoke"
else
  RES_ROOT="$WS_RESULTS"; WORK_ROOT="$WS_WORK"
fi
STATE_DIR="$WORK_ROOT/queue_state"
mkdir -p "$STATE_DIR"

# use_study <results subfolder>   e.g. use_study generation/families
use_study() {
  STUDY="$1"
  LOGDIR="$RES_ROOT/$STUDY"
  STATE="$STATE_DIR/$(echo "$STUDY" | tr '/' '_').txt"
  mkdir -p "$LOGDIR"
}

say() { echo "$(date '+%F %T') $*" | tee -a "$LOGDIR/status.txt"; }

# step <name> <module under weightspace/> [args...]
#   runs `python -m weightspace.<module> [args...]` from the repository root.
#   A failed step is recorded and the queue continues (later steps that need its output will fail too).
step() {
  local name=$1 mod=$2; shift 2
  if [ "${FORCE:-0}" != 1 ] && grep -qx "ok $name" "$STATE" 2>/dev/null; then
    say "skip  $name (finished earlier; FORCE=1 to re-run)"; return 0
  fi
  say "start $name"
  "$PY" -u -m "weightspace.$mod" "$@" > "$LOGDIR/log_$name.txt" 2>&1
  local rc=$?
  say "done  $name (exit $rc)"
  [ "$rc" = 0 ] && echo "ok $name" >> "$STATE"
  return 0
}

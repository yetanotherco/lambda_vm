#!/usr/bin/env bash
#
# Runs scripts/bench_recursion_cycles.sh across the regimes /bench-verify reports and
# appends each result — or an explicit failure note — to /tmp/recursion_result.txt for
# the bench-verify.yml PR comment.
#
# Measures the min preset against the empty diagnostic program.
set -euo pipefail

HEAD_SHA="$1"
RESULT=/tmp/recursion_result.txt
: > "$RESULT"

run_preset() {
  local preset="$1"
  local log="/tmp/recursion_out_${preset}.txt"
  if scripts/bench_recursion_cycles.sh "$HEAD_SHA" origin/main "$preset" 2>&1 | tee "$log"; then
    { echo; sed -n '/<!-- recursion-cycle-report -->/,$p' "$log"; } >> "$RESULT"
  else
    # Say it FAILED, not that it's "unavailable for these refs": the old wording read as
    # a ref-capability limit and hid a real infra bug (a shared guest target dir that
    # poisoned every regime after the first) for as long as it was there.
    { echo; echo "_(${preset} regime FAILED — see the workflow log.)_"; } >> "$RESULT"
  fi
}

run_preset min
# Post-result's raw-log fallback reads /tmp/recursion_out.txt (unsuffixed).
cp -f /tmp/recursion_out_min.txt /tmp/recursion_out.txt

#!/usr/bin/env bash
# Headless Chrome smoke test: serves this directory with COOP/COEP, opens
# test-browser.html, prints the page's result line.
#
#   ./browser-smoke.sh <data dir> <proof file> <vk file> <mode st|mt> [threads] [port]
set -euo pipefail
cd "$(dirname "$0")"
DATA=$1 PROOF=$2 VK=$3 MODE=$4 THREADS=${5:-4} PORT=${6:-8091}
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
PROFILE=$(mktemp -d)
LOG=$(mktemp)
DATA_DIR=$DATA EXIT_AFTER=1 node test-serve.mjs "$PORT" > "$LOG" 2>&1 &
SERVER=$!
sleep 1
"$CHROME" --headless=new --disable-gpu --no-first-run --no-default-browser-check \
  --user-data-dir="$PROFILE" \
  "http://localhost:$PORT/test-browser.html?mode=$MODE&threads=$THREADS&proof=$PROOF&vk=$VK" \
  > /dev/null 2>&1 &
BROWSER=$!
for _ in $(seq 1 300); do
  kill -0 "$SERVER" 2>/dev/null || break
  sleep 1
done
kill "$BROWSER" 2>/dev/null || true
kill "$SERVER" 2>/dev/null || true
wait "$BROWSER" 2>/dev/null || true
grep '^RESULT' "$LOG" || { echo "no result"; cat "$LOG"; }
rm -rf "$PROFILE" "$LOG"

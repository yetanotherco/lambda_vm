#!/bin/bash
# Design A13 window on Bulgaria (lead's order 23:40Z): pause the design B stream, run the resident series, ALWAYS
# restart the stream (trap), confirm 2 GPU apps are back.
set -uo pipefail
W=/root/zf/designA13
restart() {
  rm -f /root/zf/BUSY-designA13
  cd /root/zf/bstream && ./stream-start.sh
  sleep 45
  echo "APPS after restart: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)"
  echo "WINDOW END $(date -u +%T)"
}
trap restart EXIT
echo "WINDOW START $(date -u +%T)"
(cd /root/zf/bstream && timeout 300 ./stream-pause.sh) || echo "PAUSE rc=$?"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
echo "APPS after pause: $apps"
[ "$apps" -eq 0 ] || { echo "VERDICT: cards not idle after pause"; exit 9; }
echo "designA13 $(date -u +%FT%TZ) cards 0+1 (lead window: resident series)" > /root/zf/BUSY-designA13
cd $W && SHA=${SHA:?} CLI_SHA256=${CLI_SHA256:?} PCT=${PCT:-66} TAG=${TAG:-res} timeout ${LIMIT:-900} bash $W/designa13-bulgaria-res.sh
echo "SERIES rc=$?"
grep -h "oom" /sys/fs/cgroup/memory.events 2>/dev/null | tr '\n' ' '; echo

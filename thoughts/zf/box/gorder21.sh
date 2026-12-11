#!/bin/bash
# gorder.sh <tag> <arm-spec...>   (run from the laptop)
# Pair A/B for the owner group order (zf/pair-group-order). n20 = coordinator, n24 = resident worker, c3.
# arm-spec = NAME:WRAPPER  where WRAPPER is a file in /root/zf/gorderbin on both boxes (cli-a, cli-b, cli-ad, cli-bd).
# Each process: warm-up 25475471 then $BLOCKS. Holds /root/zf/pair.lock on both hosts. Phase "verify" checks every proof.
set -euo pipefail
TAG=$1; shift
SSH="ssh -i $HOME/.ssh/agent_key -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -o LogLevel=ERROR"
N20="$SSH -p 52754 root@175.28.230.22"; N24="$SSH -p 43434 root@113.150.232.222"  # n21 as the worker
R=/root/zf/gorder/n21-$TAG; S=/root/zf/stage-v031; B=/root/zf/gorderbin; ELF=$S/ethrex_gp2.elf; IN=${IN:-/root/zf/v031/inG}
BLOCKS=${BLOCKS:-"26603912 26605597 25481021"}
FIFO=$(mktemp -u /tmp/gorder-lock.XXXXXX); mkfifo $FIFO.a $FIFO.b
$N20 "touch /root/zf/pair.lock; flock /root/zf/pair.lock timeout 5400 sh -c 'echo LOCKED; cat > /dev/null'" < $FIFO.a > $FIFO.a.out 2>/dev/null &
$N24 "touch /root/zf/pair.lock; flock /root/zf/pair.lock timeout 5400 sh -c 'echo LOCKED; cat > /dev/null'" < $FIFO.b > $FIFO.b.out 2>/dev/null &
exec 7> $FIFO.a 8> $FIFO.b
trap 'exec 7>&- 8>&-; rm -f $FIFO.*' EXIT
for f in $FIFO.a.out $FIFO.b.out; do for i in $(seq 1 300); do grep -q LOCKED $f 2>/dev/null && break; sleep 1; done; grep -q LOCKED $f || { echo "VERDICT: BUSY lock"; exit 75; }; done
echo "locks held $(date -u +%H:%M:%SZ)"
idle() {
  for h in "$N20" "$N24"; do
    b=$($h 'u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$u" -lt 500 ] && [ "$a" -eq 0 ] || echo "busy used=$u apps=$a"' | grep busy || true)
    [ -n "$b" ] && { echo "VERDICT: REFUSED card $b"; exit 9; }
  done
  return 0
}
for h in "$N20" "$N24"; do $h "cd $B && sha256sum cli | cut -c1-16"; done
$N20 "mkdir -p $R"
run_arm() {  # run_arm <name> <wrapper> <blocks...>
  local NAME=$1 CLI=$B/$2; shift 2
  local A=$R/$NAME SER="" b
  for b in 25475471 "$@"; do SER="$SER$IN/input_$b.bin
"; done
  local TOPO="sed 's/^windows .*/windows auto/' /root/zf/pocpair/topology21g > topology"
  idle
  $N24 "mkdir -p $A && cd $A && $TOPO && (setsid nohup env CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda $CLI worker topology 0 --guest $ELF > worker.log 2>&1 < /dev/null & echo \$! > worker.pid); for i in \$(seq 1 30); do ss -ltn | grep -q ':45123 ' && break; sleep 0.5; done; ss -ltn | grep -c ':45123 '" | sed "s/^/$NAME worker listening: /"
  $N20 "mkdir -p $A/proofs && cd $A && $TOPO && printf '%s' '$SER' > series && env CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda LAMBDA_VM_CARDS=0 timeout 1200 $CLI prove $ELF --inputs - --output-dir $A/proofs --compression 3 --topology topology < series > coordinator.log 2>&1; echo rc=\$?; grep -a -E '^BLOCK SERIES' coordinator.log | sed -E 's/ · rss.*· cycles / · cycles /; s/ · input [0-9]+ B · proof .*//; s#/root/zf/[^ ]*/input_##'" | sed "s/^/$NAME /"
  $N24 "cd $A && p=\$(cat worker.pid); kill -TERM \$p 2>/dev/null; for i in \$(seq 1 30); do kill -0 \$p 2>/dev/null || break; sleep 0.5; done; kill -KILL \$p 2>/dev/null; sleep 1; nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l" | sed "s/^/$NAME n24 apps after: /"
}
for spec in "$@"; do
  case $spec in
    verify)
      $N20 "cd $R; ok=0; bad=0; for f in \$(ls */proofs/*.proof 2>/dev/null | sort -u); do
          timeout 300 $S/cli-cpu verify \$f $ELF --compression 3 --time > \$f.verify 2>&1 && rc=0 || rc=\$?
          if [ \$rc = 0 ] && grep -q 'Verification succeeded' \$f.verify; then ok=\$((ok+1)); r=OK; else bad=\$((bad+1)); r=FAIL; fi
          echo \"VERIFY \$r \$(stat -c %s \$f) \$(sha256sum \$f | cut -c1-16) \$f\"
        done; echo \"VERIFIED ok=\$ok bad=\$bad\"" ;;
    *) run_arm ${spec%%:*} ${spec##*:} $BLOCKS ;;
  esac
done
echo "VERDICT: GORDER $TAG [$*] done (n20:$R)"

#!/bin/bash
# Design A15 (from designa14-run.sh) on the lane's rented 2x 5090 (128, compression 4): FIRST visits, coordinator AND worker stage clocks.
# One prover process per arm (coordinator card 0, worker card 1); series = BLOCKS in order, each block once (a
# first visit of its tuple; the 3 named train the K/C store). Arms:
#   ordinary : prove --topology (no --fixed)                                 | worker
#   tlB      : two-leaf + K/C store + validate beside + lazy cut (A10's best) | worker
#   tlX...   : tlB + one extra env word (ARMENV_<arm>)
# Lane BUSY file is written here and removed by the lane at its end (several runs in a row).
# Usage: EXPECT_HEAD=<sha> TAG=<tag> ARMS="ordinary tlB" BLOCKS="..." bash designa11-run.sh
set -euo pipefail
export PATH=/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root CUDA_HOME=/usr/local/cuda
Q=$(awk '{ if ($1 == "max") print 0; else printf "%d", $1 / $2 }' /sys/fs/cgroup/cpu.max 2>/dev/null || echo 0)
[ "$Q" -gt 0 ] || Q=$(nproc)
export CUDA_DEVICE_ORDER=PCI_BUS_ID RAYON_NUM_THREADS=${RAYON:-$Q} ZF_A5_SHAPES=1
unset CUDA_VISIBLE_DEVICES LAMBDA_VM_CARDS || true
W=/root/zf/designA15; WT=$W/wt
HEAD=$(git -C $WT rev-parse HEAD 2>/dev/null || cat $WT/.head)
[ "$HEAD" = "${EXPECT_HEAD:?}" ] || { echo "VERDICT: HEAD $HEAD != $EXPECT_HEAD"; exit 8; }
CLI=${CLI_OVERRIDE:-$W/cli-${EXPECT_HEAD:0:9}}  # CLI_OVERRIDE: an older built cli of this lane, for a same-session A/B
if [ ! -x $CLI ]; then
  (cd $WT && CARGO_TARGET_DIR=$W/tgt-cuda cargo build --release -p cli --features cuda > $W/build-${EXPECT_HEAD:0:9}.log 2>&1) || { echo "VERDICT: build FAIL"; grep -E '^error' -A8 $W/build-${EXPECT_HEAD:0:9}.log | head -40; exit 1; }
  cp $W/tgt-cuda/release/cli $CLI
fi
echo "CLI $CLI sha $(sha256sum $CLI | cut -c1-12)"
ELF=/root/zf/designA13/in/ethrex_gp2.elf
BLOCKS=${BLOCKS:-25475471 25481021 26427147 26653148}
O=$W/${TAG:?}; mkdir -p $O
input() { [ -f /root/zf/designA13/in/input_$1.bin ] && { echo /root/zf/designA13/in/input_$1.bin; return; }; echo "MISSING $1" >&2; exit 7; }
idle() {
  local used apps; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
  if [ "$used" -ge 500 ] || [ "$apps" -ne 0 ] || pgrep -x 'cli(-[0-9a-f]+)?' >/dev/null; then echo "VERDICT: GPU-BUSY used=$used apps=$apps"; exit 9; fi
}
evict() { for f in $(for b in $BLOCKS; do input $b; done) $CLI; do python3 -I -c 'import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)' "$f"; done; sync; }
arm() { # $1 tag, $2 coordinator --fixed word (or none), $3 env words
  local m=$1 fixed=$2 ev=$3 d=$O/$1; rm -rf $d; mkdir -p $d/proofs
  local envs=(); read -r -a envs <<< "$ev"
  local c=ARMCLI_$m; local ACLI=${!c:-$CLI}
  idle; evict
  printf 'coordinator 127.0.0.1:45422\nworker 127.0.0.1:45423 1 %s\nwindows auto\ndeadlines-ms 120000 240000 240000\nnext-attempt-ms 600000\n' "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')" > $d/topology
  for b in $BLOCKS; do input $b; done > $d/list
  local cargs=(); [ "$fixed" != none ] && cargs=("--fixed=$fixed")
  echo "ARM $m cli $ACLI" > $d/cli.txt
  env "${envs[@]}" $ACLI worker $d/topology 0 --guest $ELF > $d/worker.log 2>&1 & local wk=$!
  sleep 3
  local rc=0
  env "${envs[@]}" CUDA_VISIBLE_DEVICES=0 LAMBDA_VM_CARDS=0 $ACLI prove $ELF --inputs $d/list --topology $d/topology --output-dir $d/proofs --compression 4 "${cargs[@]}" > $d/coord.log 2>&1 || rc=$?
  sleep 2; kill $wk 2>/dev/null || true; wait $wk 2>/dev/null || true
  grep -a -E "^BLOCK SERIES [0-9]" $d/coord.log | sed -E "s/^/$m: /; s/ · rss.*//" | cut -c1-200 || true
  echo "ARM $m rc=$rc"
}
for f in /root/zf/BUSY-*; do if [ -e "$f" ] && [ "$f" != /root/zf/BUSY-designA15 ]; then echo "VERDICT: other lane busy: $f $(cat $f)"; exit 9; fi; done
echo "designA15 $(date -u +%FT%TZ) cards 0+1 ($TAG)" > /root/zf/BUSY-designA15
idle
echo "TOOK CARDS $(date -u +%T)"
TL="ZF_A7_TWOLEAF=1 ZF_A6_L3TAIL=1 ZF_A7_LEFT_PCT=${PCT:-66}"
TLB="$TL ZF_A10_XSTORE=1 ZF_A10_VALIDATE=beside ZF_A10_LAZYCUT=1"
for a in ${ARMS:-ordinary tlB}; do
  case $a in
    ordinary*) arm $a none "ZF_A11_NONE=1";;
    tlB) arm tlB require "$TLB";;
    *) v=ARMENV_$a; arm $a require "$TLB ${!v:-}";;
  esac
done
echo "CARDS DONE $(date -u +%T) (BUSY-designA15 kept until the lane ends)"
echo "== sums"
for a in ${ARMS:-ordinary tlB}; do echo "SUM $a $(grep -a -o "^BLOCK SERIES [0-9]*/[0-9]*: [^ ]* · levels [0-9.]*" $O/$a/coord.log | awk '{s+=$NF; n++; printf "%s ", $NF} END{printf "| %.2f over %d", s, n}') | peak $(grep -a -o 'peak [0-9.]* GiB' $O/$a/coord.log | awk '{if ($2>m) m=$2} END{print m}') GiB"; done
for a in ${ARMS:-ordinary tlB}; do [ -f $O/$a/coord.log ] && { echo "== $a"; python3 -I /root/zf/designA13/clock.py $O/$a/coord.log $O/$a/worker.log 2>&1 | cut -c1-420 | tail -40 || true; python3 -I /root/zf/l1clock-a14.py $O/$a/coord.log || true; }; done
# Verify every proof (CPU, cards idle).
if [ "${VERIFY:-1}" = 1 ]; then
  export CUDA_VISIBLE_DEVICES= RAYON_NUM_THREADS=$Q
  for a in ${ARMS:-ordinary tlB}; do
    for p in $O/$a/proofs/*.proof; do
      [ -f "$p" ] || continue
      b=${p##*input_}; b=${b%.proof}
      if [ "${a#ordinary}" != "$a" ]; then
        ( $CLI verify $p $ELF --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY $a $b OK" ) || echo "VERIFY $a $b FAIL | $(tail -1 ${p%.proof}.verify.log | cut -c1-160)"
      else
        k=${p%.proof}.r2fk; v=ARMENV_$a
        ( eval env $TLB ${!v:-} $CLI fixed-key $ELF --proof $p --compression 4 --block $b -o $k > ${p%.proof}.key.log 2>&1 && \
          eval env $TLB ${!v:-} $CLI verify $p $ELF --fixed-key $k --compression 4 > ${p%.proof}.verify.log 2>&1 && echo "VERIFY $a $b OK" ) || echo "VERIFY $a $b FAIL | $(tail -1 ${p%.proof}.key.log | cut -c1-120) | $(tail -1 ${p%.proof}.verify.log 2>/dev/null | cut -c1-120)"
      fi
    done
  done
fi
echo "VERDICT: designA15 $TAG done $(date -u +%T)"

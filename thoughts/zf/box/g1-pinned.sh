#!/bin/bash
# G1 (measure only): control vs pinned vs the two G1 levers, same binary, alternated per round.
# Arms: control; pinned; wrap3 (pinned + ZF_POC_WRAP_AT3=4: level 3+ takes the wrap at up to 4 polys);
# held (pinned + LAMBDA_VM_LEVELS_STACKS=held: level 1's prepared stacks stay on the card);
# both (wrap3 + held). n24 only. Usage: g1-pinned.sh <EXPECT_HEAD> [rounds]
set -euo pipefail
EXPECT_HEAD=$1; ROUNDS=${2:-2}; ARMS=${ARMS:-"control pinned wrap3 held both"}
W=/root/zf/pinned; S=$W/src; R=$W/g1/$EXPECT_HEAD
[ "$(git -C $S rev-parse HEAD)" = "$EXPECT_HEAD" ] || { echo "HEAD mismatch: $(git -C $S rev-parse HEAD)"; exit 3; }
m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$m" -ge 500 ] || [ "$apps" -ne 0 ]; then echo "BUSY: gpu mem $m apps $apps"; exit 9; fi
. /root/.cargo/env
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
mkdir -p $R
cd $S
if [ ! -x $W/bin/cli-$EXPECT_HEAD ]; then
  cargo build --release -p cli --features cuda -j 30 > $R/build.log 2>&1 || { tail -30 $R/build.log; echo "VERDICT: BUILD FAILED"; exit 4; }
  mkdir -p $W/bin; cp target/release/cli $W/bin/cli-$EXPECT_HEAD
fi
BIN=$W/bin/cli-$EXPECT_HEAD
IN=/root/zf/vstep0/in
printf '%s\n' $IN/25475471.ssz $IN/25475471.ssz $IN/25481021.ssz $IN/26427147.ssz > $R/list
for i in $(seq 1 $ROUNDS); do
  for mode in $ARMS; do
    out=$R/out-$mode-$i; rm -rf $out
    e=(ZF_POC_PINNED=1)
    case $mode in
      control) e=(ZF_POC_PINNED=0) ;;
      pinned) ;;
      wrap3) e+=(ZF_POC_WRAP_AT3=4) ;;
      held) e+=(LAMBDA_VM_LEVELS_STACKS=held) ;;
      both) e+=(ZF_POC_WRAP_AT3=4 LAMBDA_VM_LEVELS_STACKS=held) ;;
    esac
    env "${e[@]}" timeout 900 $BIN prove $IN/gp2.elf --inputs $R/list --output-dir $out --compression 4 > $R/$mode-$i.log 2>&1 || echo "$mode-$i rc=$?"
    echo "== $mode-$i"; grep -E "G0 RESULT|G0 LEVEL|G1 WRAP|POC PINNED (verify|file)|LEVELS STACKS level 1" $R/$mode-$i.log | cut -c1-260
  done
done
echo "VERDICT: done, read the G0/G1 lines"

#!/bin/bash
# ethcount.sh: V-1 and F-1, the operations of one verify by kind and phase. One thread, CPU only, no timing.
# Needs EXPECT_HEAD; run from the tree. Inputs from the #1145 box directory (VM2).
set -euo pipefail
W=$(cd "$(dirname "$0")/../../.." && pwd); cd "$W"
[ "$(git rev-parse HEAD)" = "${EXPECT_HEAD:?state the head}" ] || { echo "VERDICT: FAIL, not the expected head"; exit 8; }
VM2=${VM2:-/root/zf/vmem2}; G=${G:-/root/zf/genfmt/g/gp2.elf}; D=${D:-/root/zf/genfmt/r11}; O=${O:-/root/zf/ethcount}
mkdir -p $O/lg; exec > >(tee $O/lg/run.log) 2>&1
[ -f $VM2/env.sh ] && . $VM2/env.sh
export CARGO_TARGET_DIR=$O/tgt; E="env -i PATH=/usr/bin:/bin HOME=/root"; C=$O/cli; LP=$O/lp
cargo build --release --locked -p cli --features op-count > $O/lg/build.log 2>&1 || { tail -20 $O/lg/build.log; echo "VERDICT: FAIL, build"; exit 1; }
cp $CARGO_TARGET_DIR/release/cli $C
rm -rf $O/k; mkdir $O/k; $E $C vm-key -o $O/k/vm.key > $O/lg/vmkey.log 2>&1
$E $C program-key $O/k/vm.key $G --ethrex -o $O/k/gen.pkg > $O/lg/gen.log 2>&1
bad=0
one() { # package tag file
  local l=$O/lg/$2-$(basename $3 .proof).log rc=0
  $E RAYON_NUM_THREADS=1 /usr/bin/time -f "WALL=%e RSSKB=%M" $C verify-program $1 $3 --time > $l 2>&1 || rc=$?
  echo "$2 $(basename $3) rc $rc | $(grep -a 'WALL=' $l) | $(grep -a 'Verification failed\|verified in' $l | tail -1 | cut -c1-120)"
  [ $rc = 0 ] || bad=$((bad+1))
}
for f in $VM2/pr/{25475471,25481021,26427147}.proof $VM2/hv/in/{keccak32-60M-164g,push32-60M-232g,block-26617688-99g}.proof; do one $O/k/gen.pkg gen $f; done
echo "GENERIC DONE, refused $bad"
# The tuned release of this build, as tuned.sh makes it.
cargo build --release --locked -p lambda-vm-prover --example lean_plan --features designb-v3 > $O/lg/build-lp.log 2>&1
cp $CARGO_TARGET_DIR/release/examples/lean_plan $LP
M=$O/tun; rm -rf $M; mkdir $M; T=$O/k/gen.pkg/files/one-card.tiers; B0="LAMBDA_DESIGNB_KEY=$D/rom.bin LAMBDA_DESIGNB_MACROS=$D/macros.bin"
r() { local k=$1; shift; $E RAYON_NUM_THREADS=16 "$@" > $O/lg/tun-$k.log 2>&1 || { echo "tuned step $k failed"; tail -2 $O/lg/tun-$k.log | cut -c1-400; }; }
r key $C verifier-key $G -o $M/k0.key; r rompin $LP rompin $M/k0.key $D/rom.bin $M/k1.key; r keypin $LP keypin $M/k1.key $T $M/k2.key; r keypinold $LP keypin $M/k1.key $D/one-card.tiers $M/k2old.key
for x in "" old; do python3 -I $VM2/macpin.py $M/k2$x.key $M/none$x.key $D/macros.bin; done
r kcb $B0 LAMBDA_DESIGNB_TIERS=$D/one-card.tiers $LP kcbundle $M/noneold.key $G $M/bundle.bin $(ls $D/rec/*.proof | head -24); r kcpin $LP kcpin $M/none.key $M/bundle.bin $M/v.key
r import $B0 LAMBDA_DESIGNB_TIERS=$T LAMBDA_DESIGNB_KC_BUNDLE=$M/bundle.bin $C import-release $O/k/vm.key $G --verifier-key $M/v.key --compression 4 --prover-key $M/v.key --prover-bundle $M/bundle.bin -o $M/tuned.pkg
for f in $VM2/prt/{25475471,25481021,26427147}.proof; do one $M/tuned.pkg tuned $f; done
# F-1: every other proof at hand, for its last shape (a refusal here is only a proof of another release).
keep=$bad; for f in $D/rec/*.proof; do one $O/k/gen.pkg rec $f; done; bad=$keep
grep -ah OPSHAPE $O/lg/*.log | sort | uniq -c
# Memory: DHAT's total bytes read and written on the heap, one normal file.
if command -v valgrind > /dev/null; then
  $E RAYON_NUM_THREADS=1 valgrind --tool=dhat --dhat-out-file=$O/dhat.out $C verify-program $O/k/gen.pkg $VM2/pr/25481021.proof > $O/lg/dhat.log 2>&1 || true
  grep -a 'Total:\|At t-gmax\|Reads:\|Writes:' $O/lg/dhat.log
fi
python3 -I thoughts/zf/box/ethcount.py $O/lg | tee $O/lg/tables.txt
echo "VERDICT: $([ $bad = 0 ] && echo PASS || echo FAIL), $bad of 9 verifies refused"

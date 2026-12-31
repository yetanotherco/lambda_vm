#!/bin/bash
# run1.sh: ethcount.sh's steps in the order for a short window: build, generic package, three blocks, recordings, tuned; heavy files last.
set -uo pipefail
O=/root/zf/ethcount; VM2=/root/zf/vmem2; G=/root/zf/genfmt/g/gp2.elf; D=/root/zf/genfmt/r11; cd $O/tree; mkdir -p $O/lg
[ -d $O/cargo ] || cp -r $VM2/cargo $O/cargo
export PATH=/root/zf/genfmt/rustup/toolchains/1.94.0-x86_64-unknown-linux-gnu/bin:$PATH CARGO_HOME=$O/cargo CARGO_HTTP_MULTIPLEXING=false CARGO_TARGET_DIR=$O/tgt CARGO_BUILD_JOBS=16
E="env -i PATH=/usr/bin:/bin HOME=/root"; C=$O/cli; LP=$O/lp
s() { echo "$(date -u +%T) $*"; }
s build; nice cargo build --release --locked -p cli --features op-count > $O/lg/build.log 2>&1 || { tail -20 $O/lg/build.log; s BUILDFAILED; exit 1; }
cp $CARGO_TARGET_DIR/release/cli $C; s built
rm -rf $O/k; mkdir $O/k; $E RAYON_NUM_THREADS=8 $C vm-key -o $O/k/vm.key > $O/lg/vmkey.log 2>&1 || tail -3 $O/lg/vmkey.log
$E RAYON_NUM_THREADS=8 $C program-key $O/k/vm.key $G --ethrex -o $O/k/gen.pkg > $O/lg/gen.log 2>&1 || tail -3 $O/lg/gen.log; s package
(nice cargo build --release --locked -p lambda-vm-prover --example lean_plan --features designb-v3 > $O/lg/build-lp.log 2>&1; cp $CARGO_TARGET_DIR/release/examples/lean_plan $LP; echo "$(date -u +%T) lp built") &
one() { local l=$O/lg/$2-$(basename $3 .proof).log rc=0
  $E RAYON_NUM_THREADS=1 /usr/bin/time -f "WALL=%e RSSKB=%M" $C verify-program $1 $3 --time > $l 2>&1 || rc=$?
  echo "$(date -u +%T) $2 $(basename $3) rc $rc | $(grep -a 'WALL=' $l) | $(grep -a 'Verification failed\|verified in' $l | tail -1 | cut -c1-200)"; }
for f in 25475471 25481021 26427147; do one $O/k/gen.pkg gen $VM2/pr/$f.proof; done; s NAMEDDONE
for f in $D/rec/*.proof; do one $O/k/gen.pkg rec $f; done; s RECDONE
wait; M=$O/tun; rm -rf $M; mkdir $M; T=$O/k/gen.pkg/files/one-card.tiers; B0="LAMBDA_DESIGNB_KEY=$D/rom.bin LAMBDA_DESIGNB_MACROS=$D/macros.bin"
r() { local k=$1; shift; $E RAYON_NUM_THREADS=12 "$@" > $O/lg/tun-$k.log 2>&1 || { echo "tuned step $k failed"; tail -2 $O/lg/tun-$k.log | cut -c1-400; }; }
r key $C verifier-key $G -o $M/k0.key; r rompin $LP rompin $M/k0.key $D/rom.bin $M/k1.key; r keypin $LP keypin $M/k1.key $T $M/k2.key; r keypinold $LP keypin $M/k1.key $D/one-card.tiers $M/k2old.key
for x in "" old; do python3 -I $VM2/macpin.py $M/k2$x.key $M/none$x.key $D/macros.bin; done
r kcb $B0 LAMBDA_DESIGNB_TIERS=$D/one-card.tiers $LP kcbundle $M/noneold.key $G $M/bundle.bin $(ls $D/rec/*.proof | head -24); r kcpin $LP kcpin $M/none.key $M/bundle.bin $M/v.key
r import $B0 LAMBDA_DESIGNB_TIERS=$T LAMBDA_DESIGNB_KC_BUNDLE=$M/bundle.bin $C import-release $O/k/vm.key $G --verifier-key $M/v.key --compression 4 --prover-key $M/v.key --prover-bundle $M/bundle.bin -o $M/tuned.pkg; s TUNEDPKG
for f in 25475471 25481021 26427147; do one $M/tuned.pkg tuned $VM2/prt/$f.proof; done; s TUNEDDONE
for f in push32-60M-232g keccak32-60M-164g block-26617688-99g; do one $O/k/gen.pkg gen $VM2/hv/in/$f.proof; done; s ALLDONE

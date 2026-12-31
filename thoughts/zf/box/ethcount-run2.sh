#!/bin/bash
# run2.sh: lean_plan of the very prover library the counting cli links, then the tuned package and its three blocks
set -uo pipefail
O=/root/zf/ethcount; VM2=/root/zf/vmem2; G=/root/zf/genfmt/g/gp2.elf; D=/root/zf/genfmt/r11; cd $O/tree
export PATH=/root/zf/genfmt/rustup/toolchains/1.94.0-x86_64-unknown-linux-gnu/bin:$PATH CARGO_HOME=$O/cargo CARGO_HTTP_MULTIPLEXING=false CARGO_TARGET_DIR=$O/tgt CARGO_BUILD_JOBS=16
E="env -i PATH=/usr/bin:/bin HOME=/root"; C=$O/cli; LP=$O/lp2; s() { echo "$(date -u +%T) $*"; }
s build; nice cargo build --release --locked -p lambda-vm-prover --example lean_plan --features designb-v3,op-count > $O/lg/build-lp2.log 2>&1 || { tail -5 $O/lg/build-lp2.log; s LPFAILED; exit 1; }
cp $CARGO_TARGET_DIR/release/examples/lean_plan $LP; s lp2 built
M=$O/tun2; rm -rf $M; mkdir $M; T=$O/k/gen.pkg/files/one-card.tiers; B0="LAMBDA_DESIGNB_KEY=$D/rom.bin LAMBDA_DESIGNB_MACROS=$D/macros.bin"
r() { local k=$1; shift; $E RAYON_NUM_THREADS=12 "$@" > $O/lg/tun2-$k.log 2>&1 || { echo "tuned step $k failed"; tail -2 $O/lg/tun2-$k.log | cut -c1-600; }; }
r kcb $B0 LAMBDA_DESIGNB_TIERS=$D/one-card.tiers $LP kcbundle $O/tun/noneold.key $G $M/bundle.bin $(ls $D/rec/*.proof | head -24); r kcpin $LP kcpin $O/tun/none.key $M/bundle.bin $M/v.key
r import $B0 LAMBDA_DESIGNB_TIERS=$T LAMBDA_DESIGNB_KC_BUNDLE=$M/bundle.bin $C import-release $O/k/vm.key $G --verifier-key $M/v.key --compression 4 --prover-key $M/v.key --prover-bundle $M/bundle.bin -o $M/tuned.pkg; s TUNEDPKG
for f in 25475471 25481021 26427147; do l=$O/lg/tuned-$f.log; rc=0; $E RAYON_NUM_THREADS=1 /usr/bin/time -f "WALL=%e RSSKB=%M" $C verify-program $M/tuned.pkg $VM2/prt/$f.proof --time > $l 2>&1 || rc=$?; s "tuned $f rc $rc $(grep -a 'WALL=' $l) $(grep -a 'Verification failed\|verified in' $l | tail -1 | cut -c1-300)"; done; s TUNED2DONE

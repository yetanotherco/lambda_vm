#!/bin/bash
# cheap-last-check.sh: zf/cheap-last-check on the stored proofs of the named blocks and their changed copies, and on two
# base proofs under local lookups (host only, no card).
# Env: EXPECT_HEAD, TREE (a checkout of the branch), VM2 (/root/zf/vmem2, read only), G (gp2.elf), O (own folder)
set -euo pipefail
TREE=${TREE:?}; VM2=${VM2:-/root/zf/vmem2}; G=${G:-/root/zf/genfmt/g/gp2.elf}; O=${O:-/root/zf/cheapcheck}
cd "$TREE"; [ "$(git rev-parse HEAD)" = "${EXPECT_HEAD:?}" ] || { echo "VERDICT: wrong head"; exit 2; }
mkdir -p "$O/lg"; [ -d "$O/cargo" ] || cp -r "$VM2/cargo" "$O/cargo"
export PATH=/root/zf/genfmt/rustup/toolchains/1.94.0-x86_64-unknown-linux-gnu/bin:$PATH CARGO_HOME=$O/cargo CARGO_TARGET_DIR=$O/tgt CARGO_BUILD_JOBS=16
cargo build --release --locked -p cli > "$O/lg/build.log" 2>&1; C=$O/tgt/release/cli; bad=0
rm -rf "$O/gen.pkg"; $C vm-key -o "$O/vm.key" > "$O/lg/key.log" 2>&1; $C program-key "$O/vm.key" "$G" --ethrex -o "$O/gen.pkg" > "$O/lg/gen.log" 2>&1
for f in "$VM2"/pr/*.proof "$VM2"/pr/*.bad; do
  rc=0; RAYON_NUM_THREADS=1 $C verify-program "$O/gen.pkg" "$f" --time > "$O/lg/$(basename "$f").log" 2>&1 || rc=$?
  case $f in *.proof) want=0 ;; *) want=1 ;; esac
  echo "$(basename "$f") rc $rc, expected $want"; [ "$rc" = "$want" ] || bad=1
done
make compile-programs-asm > "$O/lg/asm.log" 2>&1
cargo test --release --locked -p lambda-vm-prover --lib -- --ignored --test-threads=1 \
  a_block_with_local_lookups_proves_and_verifies each_formats_verifier_refuses_the_others_proof > "$O/lg/local.log" 2>&1 || bad=1
grep "^test \|test result" "$O/lg/local.log"; grep -q "2 passed; 0 failed" "$O/lg/local.log" || bad=1
[ $bad = 0 ] && echo "VERDICT: PASS" || echo "VERDICT: FAIL"

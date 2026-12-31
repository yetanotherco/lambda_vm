#!/bin/bash
# local-lookup-base.sh: a base proof under local lookups, proved and verified on the host (no card), and refused by the
# other format's verifier. The stored proofs and changed copies of the same head already ran on the laptop.
# Env: EXPECT_HEAD, TREE (a checkout of the branch), O (own folder; its build is removed at the end), JOBS
set -euo pipefail
TREE=${TREE:?}; O=${O:-/root/zf/cheapcheck}; JOBS=${JOBS:-16}
[ -f /root/.cargo/env ] && . /root/.cargo/env
cd "$TREE"; [ "$(git rev-parse HEAD)" = "${EXPECT_HEAD:?}" ] || { echo "VERDICT: wrong head"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "VERDICT: the tree has changes"; exit 2; }
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "VERDICT: the card is in use"; exit 9; }
if pgrep -x cargo > /dev/null || pgrep -x rustc > /dev/null || pgrep -x cli > /dev/null; then echo "VERDICT: the box is in use"; exit 9; fi
free=$(df --output=avail -BG "$(dirname "$O")" | tail -1 | tr -dc 0-9)
[ "$free" -ge "${NEED_GB:-15}" ] || { echo "VERDICT: $free GB free, ${NEED_GB:-15} needed"; exit 3; }
mkdir -p "$O/lg"; export CARGO_TARGET_DIR=$O/tgt CARGO_BUILD_JOBS=$JOBS CARGO_INCREMENTAL=0
trap 'du -sh "$O/tgt" 2>/dev/null || true; rm -rf "$O/tgt"' EXIT
make compile-programs-asm > "$O/lg/asm.log" 2>&1
rc=0; cargo test --release --locked -p lambda-vm-prover --lib -- --ignored --nocapture --test-threads=1 \
  a_block_with_local_lookups_proves_and_verifies each_formats_verifier_refuses_the_others_proof > "$O/lg/local.log" 2>&1 || rc=$?
grep -a "^test \|test result\|local keccak block\|^error" "$O/lg/local.log" || true
if [ $rc = 0 ] && grep -aq "2 passed; 0 failed" "$O/lg/local.log"; then echo "VERDICT: PASS"; else echo "VERDICT: FAIL"; exit 1; fi

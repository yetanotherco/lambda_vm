#!/bin/bash
# build-guest.sh <variant> [extra cargo args...]
# Builds the ethrex_gp2 guest against /root/zf/guestopt/v/<variant>/ethrex (GP2 crates by path),
# with line tables for the profiler. Output: /root/zf/guestopt/elf/<variant>.elf
set -euo pipefail
export PATH=/root/.cargo/bin:$PATH CARGO_NET_GIT_FETCH_WITH_CLI=true GIT_LFS_SKIP_SMUDGE=1
G=/root/zf/guestopt
V=$1; shift
D=$G/v/$V
test -d $D/ethrex/crates/guest-program-v2/crates/evm
mkdir -p $D/guest
rsync -a --delete ${GUEST_SRC:-$G/lambda/executor/programs/rust/ethrex_gp2}/ $D/guest/ --exclude target
cd $D/guest
python3 - "$D" <<'PY'
import re, sys
from pathlib import Path
d = sys.argv[1]
p = Path('Cargo.toml'); s = p.read_text()
def repl(m):
    pkg = m.group(2)
    rest = m.group(3)
    return f'{m.group(1)} = {{ path = "{d}/ethrex/crates/guest-program-v2/crates/{pkg}", package = "{pkg}"{rest} }}'
s2, n = re.subn(r'^(gp2-\w+) = \{ git = "[^"]+", rev = "[0-9a-f]+", package = "(\w+)"(.*?) \}$', repl, s, flags=re.M)
assert n == 6, n
s2 = s2.replace('path = "../../../../syscalls"', 'path = "/root/zf/guestopt/lambda/syscalls"')
s2 = s2.replace('path = "../../../../crypto/ethrex-crypto"', 'path = "/root/zf/guestopt/lambda/crypto/ethrex-crypto"')
extra = Path(d, 'guest-features.txt')
p.write_text(s2)
PY
# Optional per-variant hook, run in the copied guest crate (features, main.rs patches).
if [ -x $D/hook.sh ]; then $D/hook.sh; fi
export CARGO_TARGET_DIR=$D/target
export CFLAGS_riscv64im_lambda_vm_elf="--target=riscv64 -march=rv64im -mabi=lp64 --sysroot=/opt/lambda-vm-sysroot"
export CARGO_PROFILE_RELEASE_DEBUG=${GUEST_DEBUG:-line-tables-only}
rustup run nightly-2026-02-01 cargo build --release \
  --target $G/lambda/executor/programs/riscv64im-lambda-vm-elf.json \
  -Z build-std=core,alloc,std,compiler_builtins,panic_abort \
  -Z build-std-features=compiler-builtins-mem \
  -Z json-target-spec \
  --bin ethrex_gp2 "$@"
cp $D/target/riscv64im-lambda-vm-elf/release/ethrex_gp2 $G/elf/$V.elf
ls -la $G/elf/$V.elf
echo BUILD_OK $V

#!/bin/bash
# Native gp2-input against the usage-instrumented fork copy; runs --enrich on the five inputs.
set -euo pipefail
export PATH=/root/.cargo/bin:$PATH CARGO_NET_GIT_FETCH_WITH_CLI=true GIT_LFS_SKIP_SMUDGE=1
G=/root/zf/guestopt; D=$G/v/used
rm -rf $D/ethrex $D/gp2-input; mkdir -p $D
rsync -a $G/ethrex/ $D/ethrex/
python3 $G/used-patch.py $D/ethrex
rsync -a $G/lambda/tooling/gp2-input/ $D/gp2-input/
cd $D/gp2-input
python3 - "$D" <<'PY'
import re, sys
from pathlib import Path
d = sys.argv[1]
p = Path('Cargo.toml'); s = p.read_text()
s, n = re.subn(r'^(gp2-\w+) = \{ git = "[^"]+", rev = "[0-9a-f]+", package = "(\w+)"(.*?) \}$',
               lambda m: f'{m.group(1)} = {{ path = "{d}/ethrex/crates/guest-program-v2/crates/{m.group(2)}", package = "{m.group(2)}"{m.group(3)} }}', s, flags=re.M)
assert n == 3, n
s = s.replace('path = "../../crypto/ethrex-crypto"', 'path = "/root/zf/guestopt/lambda/crypto/ethrex-crypto"')
p.write_text(s)
PY
export CARGO_TARGET_DIR=$D/target-input
rustup run nightly-2026-02-01 cargo build --release 2>&1 | tail -3
mkdir -p $G/out/used
for B in 26593083 26593071 26593082 26593094 26593089; do
  python3 - $G/inputs/input_$B.bin $G/out/used/legacy_$B.bin <<'PY'
import sys
b = open(sys.argv[1], 'rb').read()
if b[:4] == b'LPR1':
    n = int.from_bytes(b[4:8], 'little'); b = b[8:8 + n]
open(sys.argv[2], 'wb').write(b)
PY
  echo "== $B"; $D/target-input/release/gp2-input --enrich $G/out/used/legacy_$B.bin $G/out/used/re_$B.bin 2>&1 | grep -e USAGE -e "native result" | cut -c1-260
done

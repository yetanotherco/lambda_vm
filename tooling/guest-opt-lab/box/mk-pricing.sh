#!/bin/bash
# Pricing variants: same GP2 source as ctl, one thing changed each.
set -euo pipefail
G=/root/zf/guestopt
for V in nobswap notail kecc20k; do
  mkdir -p $G/v/$V; rsync -a --delete $G/ethrex/ $G/v/$V/ethrex/
done
cat > $G/v/nobswap/hook.sh <<'H'
#!/bin/bash
set -e
grep -q '"masked-bswap", ' Cargo.toml && sed -i 's/"masked-bswap", //' Cargo.toml
grep -n 'gp2-evm' Cargo.toml
H
cat > $G/v/notail/hook.sh <<'H'
#!/bin/bash
set -e
grep -q '"tail-calls", ' Cargo.toml && sed -i 's/"tail-calls", //' Cargo.toml
grep -n 'gp2-evm' Cargo.toml
H
cat > $G/v/kecc20k/hook.sh <<'H'
#!/bin/bash
set -e
python3 - <<'PY'
from pathlib import Path
p = Path('src/main.rs'); s = p.read_text()
a = "    let crypto = crypto::LambdaCrypto::new(records);\n"
assert s.count(a) == 1
# One extra Keccak-256 call over the first 2,719,999 bytes of the input: 20,000 permutations.
s = s.replace(a, a + "    {\n        let extra = &input[..2_719_999];\n        let digest = gp2_crypto::Crypto::keccak256(&crypto, extra);\n        assert!(digest.0[0] as usize + extra.len() > 0);\n    }\n")
p.write_text(s)
PY
grep -n "2_719_999" src/main.rs
H
chmod +x $G/v/*/hook.sh
for V in nobswap notail kecc20k; do (cd $G && ./build-guest.sh $V > logs/build-$V.log 2>&1; tail -1 logs/build-$V.log) & done
wait

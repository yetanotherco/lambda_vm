#!/bin/bash
set -e
cd /root/zf/guestopt
mkdir -p v/sha2m7 && rsync -a --delete ethrex/ v/sha2m7/ethrex/
cat > v/sha2m7/hook.sh <<"H"
#!/bin/bash
set -e
python3 - <<"PY"
from pathlib import Path
p = Path("src/main.rs"); s = p.read_text()
a = "    let crypto = crypto::LambdaCrypto::new(records);\n"
assert s.count(a) == 1
# One extra SHA-256 over the first 2,719,999 bytes of the input: 42,500 compressions.
s = s.replace(a, a + "    {\n        let extra = &input[..2_719_999];\n        let digest = gp2_crypto::Crypto::sha256(&crypto, extra);\n        assert!(digest.0[0] as usize + extra.len() > 0);\n    }\n")
p.write_text(s)
PY
grep -n "2_719_999" src/main.rs
H
chmod +x v/sha2m7/hook.sh
./build-guest.sh sha2m7 > logs/build-sha2m7.log 2>&1
./cycles.sh sha2m7 > logs/cycles-sha2m7.log 2>&1

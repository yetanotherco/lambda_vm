#!/bin/bash
# mk-pad.sh : control guest with 8 MB of unused bytes in the program image (the price of a larger ELF)
set -e
G=/root/zf/guestopt; V=pad8m
mkdir -p $G/v/$V; rsync -a --delete $G/ethrex/ $G/v/$V/ethrex/
cat > $G/v/$V/hook.sh <<"H"
#!/bin/bash
set -e
head -c 8388608 /dev/urandom > src/pad.bin
python3 - <<"PY"
from pathlib import Path
p = Path("src/main.rs"); s = p.read_text()
a = "    let crypto = crypto::LambdaCrypto::new(records);\n"
assert s.count(a) == 1
s = s.replace(a, a + "    {\n        static PAD: &[u8] = include_bytes!(\"pad.bin\");\n        let at = core::hint::black_box(input.len()) % PAD.len();\n        assert!(PAD[at] as usize + input.len() > 0);\n    }\n")
p.write_text(s)
PY
grep -n "pad.bin" src/main.rs
H
chmod +x $G/v/$V/hook.sh
cd $G && ./build-guest.sh $V > logs/build-$V.log 2>&1 || { tail -30 logs/build-$V.log; exit 1; }
tail -1 logs/build-$V.log
./cycles.sh $V | grep 26593082

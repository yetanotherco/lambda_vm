#!/bin/bash
# mk-cdict.sh <variant> <guest features csv> <evm features csv or -> : build from src-cdict + guest-cdict; cycles on stripped inputs
set -e
G=/root/zf/guestopt; V=$1; GF=$2; FEATS=${3:--}
mkdir -p $G/v/$V; rsync -a --delete $G/src-cdict/ $G/v/$V/ethrex/
cat > $G/v/$V/hook.sh <<H
#!/bin/bash
set -e
if [ "$FEATS" != "-" ]; then for f in \$(echo "$FEATS" | tr ',' ' '); do sed -i "s/\"lane-sum\"\]/\"lane-sum\", \"\$f\"]/" Cargo.toml; done; fi
grep -n 'gp2-evm' Cargo.toml
H
chmod +x $G/v/$V/hook.sh
cd $G && GUEST_SRC=$G/guest-cdict ./build-guest.sh $V --features $GF > logs/build-$V.log 2>&1 || { tail -40 logs/build-$V.log; exit 1; }
tail -1 logs/build-$V.log
mkdir -p $G/inputs-strip $G/out/$V
for B in 26593083 26593071 26593082 26593094 26593089; do
  python3 $G/strip-codes.py $G/guest-cdict/src/code_dict.sha256 $G/inputs/input_$B.bin $G/inputs-strip/input_$B.bin
done
for B in 26593083 26593071 26593082 26593094 26593089; do
  ( $G/lambda/target/release/cli execute $G/elf/$V.elf --private-input $G/inputs-strip/input_$B.bin --cycles > $G/out/$V/cycles_$B.txt 2>&1; echo "rc=$?" >> $G/out/$V/cycles_$B.txt ) &
done
wait
for B in 26593083 26593071 26593082 26593094 26593089; do echo "$V $B $(grep -e "^Cycles" -e "^Keccak calls" -e "^Sha256 calls" -e "^Dma rows" -e "^Jumpdest rows" -e "^rc=" $G/out/$V/cycles_$B.txt | tr "\n" " ")"; done

#!/bin/bash
# mk-variant.sh <variant> <src-tree> [evm features to add, comma separated] : copy src tree, add features, build, count cycles
set -euo pipefail
G=/root/zf/guestopt; V=$1; SRC=$2; FEATS=${3:-}
mkdir -p $G/v/$V; rsync -a --delete $SRC/ $G/v/$V/ethrex/
cat > $G/v/$V/hook.sh <<H
#!/bin/bash
set -e
for f in \$(echo "$FEATS" | tr ',' ' '); do
  sed -i "s/\"lane-sum\"\]/\"lane-sum\", \"\$f\"]/" Cargo.toml
done
grep -n 'gp2-evm' Cargo.toml
H
chmod +x $G/v/$V/hook.sh
cd $G && ./build-guest.sh $V > logs/build-$V.log 2>&1 || { tail -30 logs/build-$V.log; exit 1; }
tail -1 logs/build-$V.log
./cycles.sh $V

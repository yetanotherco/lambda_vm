#!/bin/bash
# mk-ctab.sh <variant> <evm features csv or -> : build with the code-table guest crate and fork source src-ctab
set -e
G=/root/zf/guestopt; V=$1; FEATS=${2:--}
mkdir -p $G/v/$V; rsync -a --delete $G/src-ctab/ $G/v/$V/ethrex/
cat > $G/v/$V/hook.sh <<H
#!/bin/bash
set -e
if [ "$FEATS" != "-" ]; then for f in \$(echo "$FEATS" | tr ',' ' '); do sed -i "s/\"lane-sum\"\]/\"lane-sum\", \"\$f\"]/" Cargo.toml; done; fi
grep -n 'gp2-evm' Cargo.toml
H
chmod +x $G/v/$V/hook.sh
cd $G && GUEST_SRC=$G/guest-ctab ./build-guest.sh $V --features code-table > logs/build-$V.log 2>&1 || { tail -40 logs/build-$V.log; exit 1; }
tail -1 logs/build-$V.log
./cycles.sh $V

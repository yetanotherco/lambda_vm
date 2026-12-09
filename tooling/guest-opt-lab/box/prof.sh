#!/bin/bash
# prof.sh <variant> : gp2_profile on the 5 blocks (parallel)
G=/root/zf/guestopt
P=$G/lambda/target/release/examples/gp2_profile
V=$1
mkdir -p $G/out/$V
for B in 26593083 26593071 26593082 26593094 26593089; do
  ( $P $G/elf/$V.elf $G/inputs/input_$B.bin $G/out/$V/prof_$B > $G/out/$V/prof_$B.txt 2>&1; echo "rc=$?" >> $G/out/$V/prof_$B.txt ) &
done
wait
tail -n 3 $G/out/$V/prof_*.txt

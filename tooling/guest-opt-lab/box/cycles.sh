#!/bin/bash
# cycles.sh <variant>...  : cli execute --cycles for each variant ELF on the 5 blocks (parallel)
G=/root/zf/guestopt
CLI=$G/lambda/target/release/cli
for V in "$@"; do
  mkdir -p $G/out/$V
  for B in 26593083 26593071 26593082 26593094 26593089; do
    ( $CLI execute $G/elf/$V.elf --private-input $G/inputs/input_$B.bin --cycles > $G/out/$V/cycles_$B.txt 2>&1; echo "rc=$?" >> $G/out/$V/cycles_$B.txt ) &
  done
done
wait
for V in "$@"; do
  for B in 26593083 26593071 26593082 26593094 26593089; do
    echo "$V $B $(grep -e '^Cycles' -e '^rc=' $G/out/$V/cycles_$B.txt | tr '\n' ' ')"
  done
done

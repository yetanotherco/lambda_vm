#!/bin/bash
# annot.sh <variant> <block> <symbol-regex> : disassembly of the first matching function annotated with pc counts
G=/root/zf/guestopt
V=$1; B=$2; PAT=$3
SYM=$(llvm-nm -C $G/elf/$V.elf | grep -E "$PAT" | head -1)
ADDR=$(echo $SYM | awk '{print $1}')
echo "# $SYM"
NEXT=$(llvm-nm -n $G/elf/$V.elf | grep -v " \.L" | awk -v a=$ADDR 'f && $1!=a {print $1; exit} $1==a {f=1}')
llvm-objdump -d --no-show-raw-insn --start-address=0x$ADDR --stop-address=0x$NEXT $G/elf/$V.elf | python3 -c "
import sys
cnt={}
for l in open('$G/out/$V/prof_$B.pcs.tsv'):
    pc,n=l.split(); cnt[int(pc,16)]=int(n)
for l in sys.stdin:
    p=l.split(':')[0].strip()
    try: a=int(p,16)
    except: print(l.rstrip()); continue
    print('%10d %s'%(cnt.get(a,0), l.rstrip()))
"

#!/bin/bash
# usage: run_cm_suite.sh <devmatch>   (VK_DRIVER_FILES selects the driver)
# Every A/B/C memory layout combination x accumulator type x size x input mode, full CPU compare.
cd "$(dirname "$0")"; dev=${1:-TITAN}; fail=0; n=0
for acc in 32 16; do
  if [ $acc = 32 ]; then pre=cm_tile; sizes=("16 16 16" "48 64 32" "256 256 256" "1024 1024 1024"); else pre=cm_tile16; sizes=("16 16 16" "48 64 32" "256 256 64" "1024 1024 64"); fi
  for l in 000 001 010 011 100 101 110 111; do
    for dims in "${sizes[@]}"; do
      for mode in 0 1; do
        out=$(timeout 300 ./cm_verify ${pre}_$l.spv "$dev" ${l:0:1} ${l:1:1} ${l:2:1} $dims $mode 0 $acc 2>&1); rc=$?
        n=$((n+1)); [ $rc -ne 0 ] && fail=$((fail+1))
        echo "acc=f$acc LA=${l:0:1} LB=${l:1:1} LC=${l:2:1} dims=[$dims] mode=$mode rc=$rc :: $(echo "$out" | grep -E "^verify" | head -1)"
      done
    done
  done
done
echo "SUITE: $((n-fail))/$n passed"

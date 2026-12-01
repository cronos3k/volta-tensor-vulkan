#!/bin/sh
# Build and run every "de-crutch" level on the Titan V through the pure-Vulkan host (../vkcuda_bridge/vkcuda_gemm).
# Level 1/2 need ptxas (and nothing else from CUDA). Level 3 runs python3 only -- it is executed with an
# emptied PATH so that no NVIDIA tool can be picked up by accident.
set -e
cd "$(dirname "$0")"
H=../vkcuda_bridge/vkcuda_gemm
PY=$(command -v python3)
run() {  # cubin entry tile [bench-size]
    echo "--- $1 :: $2  (full check 1024^3)"
    timeout 100 $H "$1" "$2" "$3" 1 1024 1024 1024 0 | grep -E "^verify|^RESULT"
    echo "--- $1 :: $2  (4096^3, sampled check + bench)"
    timeout 100 $H "$1" "$2" "$3" 1 4096 4096 4096 "${4:-10}" | grep -E "^verify|^bench|^RESULT"
}
echo "== $(uname -sr), $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), $(date -u)"
echo "== reference: nvcc-built cubin (../vkcuda_bridge/gemm.cubin)"
run ../vkcuda_bridge/gemm.cubin gemm_blk 64

echo "== LEVEL 1: nvcc-emitted PTX -> ptxas -> cubin   (tools: ptxas)"
ptxas -arch=sm_70 ../vkcuda_bridge/gemm.ptx -o level1/ours.cubin
cmp level1/ours.cubin ../vkcuda_bridge/gemm.cubin && echo "byte-identical to the nvcc -cubin output"
run level1/ours.cubin gemm_blk 64

echo "== LEVEL 2: hand-written / script-generated PTX -> ptxas -> cubin   (tools: ptxas)"
ptxas -arch=sm_70 level2/gemm_hand.ptx -o level2/gemm_hand.cubin
python3 level2/gen_blk_ptx.py 4 > level2/gemm_blk_gen.ptx
ptxas -arch=sm_70 level2/gemm_blk_gen.ptx -o level2/gemm_blk_gen.cubin
run level2/gemm_hand.cubin gemm_wmma 16 3
run level2/gemm_hand.cubin gemm_mma16 16 3
run level2/gemm_hand.cubin gemm_mma8 8 3
run level2/gemm_blk_gen.cubin gemm_wmma_blk 64

echo "== LEVEL 3: SASS -> cubin with our own assembler + ELF writer   (tools: python3 only, PATH emptied)"
cd level3
echo "-- 3a: machine words from the listing's hex column, our ELF container"
env -i PATH=/nonexistent "$PY" build_3a.py ../../vkcuda_bridge/gemm.sass.txt gemm_3a.cubin
echo "-- 3b: listing text -> .sasm -> our encoder -> our ELF container"
env -i PATH=/nonexistent "$PY" listing2sasm.py ../../vkcuda_bridge/gemm.sass.txt gemm_reasm.sasm gemm_blk=0x40,0x80,0xc0
env -i PATH=/nonexistent "$PY" sasm.py gemm_reasm.sasm gemm_3b.cubin
echo "-- 3c: hand-written SASS (gemm_hand.sasm) -> our encoder -> our ELF container"
env -i PATH=/nonexistent "$PY" sasm.py gemm_hand.sasm gemm_3c.cubin
cd ..
run level3/gemm_3a.cubin gemm_blk 64
run level3/gemm_3b.cubin gemm_blk 64
run level3/gemm_3b.cubin gemm 16 3
run level3/gemm_3c.cubin gemm_sass 16 3

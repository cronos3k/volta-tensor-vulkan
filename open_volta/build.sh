#!/bin/bash
# Needs: libvulkan-dev glslang-tools gcc (with OpenMP)
set -e; cd "$(dirname "$0")"
gcc -O2 vecadd.c -o vecadd -lvulkan
gcc -O2 -fopenmp cm_verify.c -o cm_verify -lvulkan -lm
gcc -O2 vknvx_gemm.c -o vknvx_gemm -lvulkan -lm
glslangValidator --quiet -V vecadd.comp -o vecadd.spv
for l in 000 001 010 011 100 101 110 111; do
  D="-DLA=${l:0:1} -DLB=${l:1:1} -DLC=${l:2:1}"
  glslangValidator --quiet --target-env vulkan1.3 -S comp $D cm_tile.comp -o cm_tile_$l.spv
  glslangValidator --quiet --target-env vulkan1.3 -S comp $D -DCT=float16_t cm_tile.comp -o cm_tile16_$l.spv
done
echo built

#!/bin/sh
# Kernel: CUDA toolkit used only at build time. Host: links Vulkan only.
set -e
cd "$(dirname "$0")"
nvcc -arch=sm_70 -O3 -ptx gemm.cu -o gemm.ptx
nvcc -arch=sm_70 -O3 -cubin gemm.cu -o gemm.cubin
cuobjdump -sass gemm.cubin > gemm.sass.txt
echo "HMMA.884 lines in SASS: $(grep -c HMMA.884 gemm.sass.txt)"
gcc -O2 -Wall -o vkcuda_gemm vkcuda_gemm.c -lvulkan -lm
echo "host links:"; ldd vkcuda_gemm | grep -i -E "vulkan|cuda" || true

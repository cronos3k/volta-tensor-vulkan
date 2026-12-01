#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "== probe =="
gcc -O2 coopmat_probe.c -o coopmat_probe -lvulkan
echo "== shaders (GLSL coopmat -> SPIR-V) =="
glslangValidator --target-env vulkan1.3 -S comp gemm.comp       -o gemm.spv
glslangValidator --target-env vulkan1.3 -S comp gemm_naive.comp -o gemm_naive.spv
echo "== runner =="
gcc -O2 runner.c -o runner -lvulkan
echo "built OK"

#!/bin/bash
set -e; cd "$(dirname "$0")"
glslangValidator --target-env vulkan1.3 -S comp gemm.comp -o gemm.spv
glslangValidator --target-env vulkan1.3 -S comp gemm_naive.comp -o gemm_naive.spv
gcc -O2 runner.c -o runner -lvulkan; echo built

// Tensor-core FP16 -> FP32 GEMM kernels for launch through VK_NV_cuda_kernel_launch.
// C (MxN, f32, row-major) = A (MxK, f16, row-major) * B (KxN, f16, row-major)
// M, N, K must be multiples of the tile sizes noted per kernel.
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

// Simple: one warp -> one 16x16 output tile. grid = (N/16/warps, M/16), block = 32*warps.
extern "C" __global__ void gemm(const __half* A, const __half* B, float* C, int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int ti = blockIdx.y * 16;
    int tj = (blockIdx.x * warps + warp) * 16;
    if (ti >= M || tj >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(fa, A + (size_t)ti * K + k, K);
        wmma::load_matrix_sync(fb, B + (size_t)k * N + tj, N);
        wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(C + (size_t)ti * N + tj, fc, N, wmma::mem_row_major);
}

// Register-blocked: one warp -> one (16*TB)x(16*TB) output block, TB*TB accumulators,
// 2*TB fragment loads per TB*TB HMMA ops. grid = (N/(16*TB)/warps, M/(16*TB)), block = 32*warps.
#define TB 4
extern "C" __global__ void gemm_blk(const __half* A, const __half* B, float* C, int M, int N, int K)
{
    int warp = threadIdx.x >> 5;
    int warps = blockDim.x >> 5;
    int ti = blockIdx.y * 16 * TB;
    int tj = (blockIdx.x * warps + warp) * 16 * TB;
    if (ti >= M || tj >= N) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[TB];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[TB];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[TB][TB];
    for (int i = 0; i < TB; i++)
        for (int j = 0; j < TB; j++) wmma::fill_fragment(fc[i][j], 0.0f);
    for (int k = 0; k < K; k += 16) {
        for (int i = 0; i < TB; i++) wmma::load_matrix_sync(fa[i], A + (size_t)(ti + 16 * i) * K + k, K);
        for (int j = 0; j < TB; j++) wmma::load_matrix_sync(fb[j], B + (size_t)k * N + tj + 16 * j, N);
        for (int i = 0; i < TB; i++)
            for (int j = 0; j < TB; j++) wmma::mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
    }
    for (int i = 0; i < TB; i++)
        for (int j = 0; j < TB; j++)
            wmma::store_matrix_sync(C + (size_t)(ti + 16 * i) * N + tj + 16 * j, fc[i][j], N, wmma::mem_row_major);
}

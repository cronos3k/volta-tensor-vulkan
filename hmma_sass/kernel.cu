// Minimal Volta tensor-core tile: D(16x16 f32) = A(16x16 f16) * B(16x16 f16) + C(16x16 f32)
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;

extern "C" __global__ void wmma_tile(const half *a, const half *b, const float *c, float *d)
{
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::load_matrix_sync(fa, a, 16);
    wmma::load_matrix_sync(fb, b, 16);
    wmma::load_matrix_sync(fc, c, 16, wmma::mem_row_major);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync(d, fc, 16, wmma::mem_row_major);
}

// Fragment-layout probes: dump raw fragment elements x[i] per thread (A/B: 16 elems/thread, C: 8).
extern "C" __global__ void dump_a(const half *a, float *out)   // out[32*16]
{
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> f;
    wmma::load_matrix_sync(f, a, 16);
    for (int i = 0; i < f.num_elements; i++) out[threadIdx.x * 16 + i] = __half2float(f.x[i]);
}
extern "C" __global__ void dump_b(const half *b, float *out)
{
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> f;
    wmma::load_matrix_sync(f, b, 16);
    for (int i = 0; i < f.num_elements; i++) out[threadIdx.x * 16 + i] = __half2float(f.x[i]);
}
extern "C" __global__ void dump_c(const float *c, float *out)
{
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> f;
    wmma::load_matrix_sync(f, c, 16, wmma::mem_row_major);
    for (int i = 0; i < f.num_elements; i++) out[threadIdx.x * 8 + i] = f.x[i];
}

#include <vx_spawn2.h>
#include "common.h"

static inline float bf16_to_fp32(uint16_t v) {
    uint32_t bits = ((uint32_t)v) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {

    auto A = reinterpret_cast<uint16_t*>(arg->A_addr);
    auto x = reinterpret_cast<uint16_t*>(arg->x_addr);
    auto y = reinterpret_cast<float*>(arg->y_addr);

    uint32_t M = arg->M;
    uint32_t N = arg->N;

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= (int)M)
        return;

    float sum = 0.0f;

    for (uint32_t col = 0; col < N; col++) {
        float a = bf16_to_fp32(A[row*N+col]);
        float b = bf16_to_fp32(x[col]);

        sum += a * b;
    }

    y[row] = sum;
}

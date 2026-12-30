
#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {

    auto A = reinterpret_cast<float*>(arg->A_addr);
    auto x = reinterpret_cast<float*>(arg->x_addr);
    auto y = reinterpret_cast<float*>(arg->y_addr);

    uint32_t M = arg->M;
    uint32_t N = arg->N;

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= (int)M)
        return;

    float sum = 0.0f;

    for (uint32_t col = 0; col < N; col++) {
        sum += A[row * N + col] * x[col];
    }

    y[row] = sum;
}

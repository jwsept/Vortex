#include <vx_spawn2.h>
#include "common.h"

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {

    auto w  = reinterpret_cast<const int8_t*>(arg->w_addr);
    auto x  = reinterpret_cast<const int8_t*>(arg->x_addr);
    auto ws = reinterpret_cast<const float*>(arg->ws_addr);
    auto xs = reinterpret_cast<const float*>(arg->xs_addr);
    auto y  = reinterpret_cast<float*>(arg->y_addr);

    uint32_t M = arg->M;
    uint32_t N = arg->N;
    uint32_t GS = arg->GS;

    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M)
        return;

    if (GS == 0 || N % GS != 0)
        return;

    float val = 0.0f;

    for (uint32_t j = 0; j < N; j += GS) {

        int32_t ival = 0;

        for (uint32_t k = 0; k < GS; k++) {
            ival += (int32_t)x[j + k]
                  * (int32_t)w[row * N + j + k];
        }

        val += (float)ival
             * ws[(row * N + j) / GS]
             * xs[j / GS];
    }

    y[row] = val;
}

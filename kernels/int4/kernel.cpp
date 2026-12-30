#include <vx_spawn2.h>
#include "common.h"

static inline int unpack4(uint32_t word, int lane) {
    int v = (word >> (4 * lane)) & 15u;
    return v >= 8 ? v - 16 : v;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
    auto w = reinterpret_cast<uint32_t*>(arg->w_addr);
    auto x = reinterpret_cast<uint32_t*>(arg->x_addr);
    auto ws = reinterpret_cast<float*>(arg->ws_addr);
    auto xs = reinterpret_cast<float*>(arg->xs_addr);
    auto y = reinterpret_cast<float*>(arg->y_addr);

    int n = arg->N;
    int gs = arg->GS;

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= (int)arg->M)
        return;

    float sum = 0.0f;

    for (int j = 0; j < n; j += gs) {
        int32_t acc = 0;

        for (int k = 0; k < gs; k += 8) {
            uint32_t pw = w[(row*n+j+k)/8];
            uint32_t px = x[(j+k)/8];

            for (int t = 0; t < 8; t++) {
                acc += unpack4(pw,t) * unpack4(px,t);
            }
        }

        sum += (float)acc
             * ws[(row*n+j)/gs]
             * xs[j/gs];
    }

    y[row] = sum;
}

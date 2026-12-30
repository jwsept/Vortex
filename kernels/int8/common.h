#pragma once
#include <stdint.h>

typedef struct {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t ws_addr;
    uint64_t xs_addr;
    uint64_t y_addr;

    uint32_t M;
    uint32_t N;
    uint32_t GS;
} kernel_arg_t;

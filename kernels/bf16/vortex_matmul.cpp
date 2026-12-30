#include <vortex2.h>
#include <cstdio>
#include <cstdlib>
#include "common.h"

static vx_device_h device = nullptr;
static vx_queue_h queue = nullptr;
static vx_module_h module = nullptr;
static vx_kernel_h kernel = nullptr;

#define CHECK(expr) do { \
    int ret = (expr); \
    if (ret != 0) { \
        fprintf(stderr, "%s failed: %d\n", #expr, ret); \
        exit(1); \
    } \
} while (0)

extern "C" void vortex_init() {
    CHECK(vx_device_open(0, &device));

    vx_queue_info_t qi = {
        sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0
    };

    CHECK(vx_queue_create(device, &qi, &queue));
    CHECK(vx_module_load_file(device, "kernel.vxbin", &module));
    CHECK(vx_module_get_kernel(module, "main", &kernel));
}

extern "C" void vortex_matmul_bf16(
    float* xout, const uint16_t* x, const uint16_t* w, int n, int d
) {
    vx_buffer_h A, X, Y;
    kernel_arg_t arg = {};

    arg.M = d;
    arg.N = n;

    size_t A_size = (size_t)d * n * sizeof(uint16_t);
    size_t X_size = (size_t)n * sizeof(uint16_t);
    size_t Y_size = (size_t)d * sizeof(float);

    CHECK(vx_buffer_create(device, A_size, VX_MEM_READ, &A));
    CHECK(vx_buffer_create(device, X_size, VX_MEM_READ, &X));
    CHECK(vx_buffer_create(device, Y_size, VX_MEM_WRITE, &Y));

    CHECK(vx_buffer_address(A, &arg.A_addr));
    CHECK(vx_buffer_address(X, &arg.x_addr));
    CHECK(vx_buffer_address(Y, &arg.y_addr));

    CHECK(vx_enqueue_write(queue, A, 0, w, A_size, 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(queue, X, 0, x, X_size, 0, nullptr, nullptr));

    uint32_t grid[1], block[1];
    CHECK(vx_device_max_occupancy_grid(
        device, 1, &arg.M, grid, block
    ));

    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel = kernel;
    li.args_host = &arg;
    li.args_size = sizeof(arg);
    li.ndim = 1;
    li.grid_dim[0] = grid[0];
    li.block_dim[0] = block[0];

    vx_event_h launch_ev = nullptr;
    vx_event_h read_ev = nullptr;

    CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(
        queue, xout, Y, 0, Y_size, 1, &launch_ev, &read_ev
    ));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));

    vx_event_release(read_ev);
    vx_event_release(launch_ev);

    vx_buffer_release(A);
    vx_buffer_release(X);
    vx_buffer_release(Y);
}

extern "C" void vortex_cleanup() {
    vx_kernel_release(kernel);
    vx_module_release(module);
    vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
}

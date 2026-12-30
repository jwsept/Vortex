#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>

extern "C" void vortex_init();
extern "C" void vortex_cleanup();

extern "C" void vortex_matmul_bf16(
    float*, const uint16_t*, const uint16_t*,
    int, int
);

constexpr int M = 4;
constexpr int N = 64;

uint16_t to_bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t bias = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + bias) >> 16;
}

float to_fp32(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

int main() {
    uint16_t x[N];
    uint16_t w[M*N];

    float cpu[M] = {};
    float gpu[M] = {};

    srand(42);

    for (int i = 0; i < N; i++)
        x[i] = to_bf16(
            2.0f * rand() / RAND_MAX - 1.0f
        );

    for (int i = 0; i < M*N; i++)
        w[i] = to_bf16(
            2.0f * rand() / RAND_MAX - 1.0f
        );

    // CPU reference
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            cpu[i] = std::fma(
                to_fp32(w[i*N+j]),
                to_fp32(x[j]),
                cpu[i]
            );
        }
    }

    // Vortex execution
    vortex_init();

    vortex_matmul_bf16(gpu, x, w, N, M);

    int errors = 0;

    for (int i = 0; i < M; i++) {
        float err = std::fabs(cpu[i] - gpu[i]);

        printf("Row %d | CPU: %.8f | GPU: %.8f | Error: %.8f\n",
               i, cpu[i], gpu[i], err);

        if (!std::isfinite(err) || err > 1e-5f)
            errors++;
    }

    vortex_cleanup();

    printf("%s\n", errors ? "FAILED!" : "PASSED!");

    return errors != 0;
}

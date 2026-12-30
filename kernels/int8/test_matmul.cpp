#include <cstdio>
#include <cstdint>
#include <cmath>

extern "C" void vortex_init();
extern "C" void vortex_cleanup();

extern "C" void vortex_matmul_int8(
    float*, const int8_t*, const int8_t*,
    const float*, const float*, int, int, int
);

int main() {
    constexpr int M = 4;
    constexpr int N = 64;
    constexpr int GS = 32;

    int8_t w[M * N];
    int8_t x[N];

    float ws[M * N / GS];
    float xs[N / GS];

    float cpu[M] = {};
    float gpu[M] = {};

    // Generate INT8 data
    for (int i = 0; i < M * N; i++)
        w[i] = (i * 7 % 255) - 127;

    for (int i = 0; i < N; i++)
        x[i] = (i * 13 % 255) - 127;

    // Group scales
    for (int i = 0; i < M * N / GS; i++)
        ws[i] = 0.01f * (i + 1);

    xs[0] = 0.02f;
    xs[1] = 0.05f;

    // CPU reference
    for (int i = 0; i < M; i++) {
        float val = 0.0f;

        for (int j = 0; j < N; j += GS) {
            int32_t ival = 0;

            for (int k = 0; k < GS; k++) {
                ival += (int32_t)x[j+k]
                      * (int32_t)w[i*N+j+k];
            }

            val += (float)ival
                 * ws[(i*N+j)/GS]
                 * xs[j/GS];
        }

        cpu[i] = val;
    }

    // Vortex GPU
    vortex_init();

    vortex_matmul_int8(
        gpu, x, w, xs, ws, N, M, GS
    );

    // Compare
    int errors = 0;

    for (int i = 0; i < M; i++) {
        float err = fabsf(cpu[i] - gpu[i]);

        printf("Row %d | CPU: %.8f | GPU: %.8f | Error: %.8f\n",
               i, cpu[i], gpu[i], err);

        if (!std::isfinite(gpu[i]) ||
            err > 1e-5f + 1e-6f * fabsf(cpu[i]))
            errors++;
    }

    vortex_cleanup();

    printf("%s\n", errors == 0 ? "PASSED!" : "FAILED!");

    return errors != 0;
}

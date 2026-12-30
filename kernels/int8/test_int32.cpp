#include <cstdio>
#include <cstdint>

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

    int8_t w[M*N];
    int8_t x[N];

    float ws[M*N/GS];
    float xs[N/GS];
    float gpu[M] = {};

    for (int i = 0; i < M*N; i++)
        w[i] = (i*7 % 255) - 127;

    for (int i = 0; i < N; i++)
        x[i] = (i*13 % 255) - 127;

    for (int i = 0; i < M*N/GS; i++)
        ws[i] = 1.0f;

    vortex_init();

    int errors = 0;

    for (int g = 0; g < N/GS; g++) {

        for (int i = 0; i < N/GS; i++)
            xs[i] = (i == g) ? 1.0f : 0.0f;

        vortex_matmul_int8(
            gpu, x, w, xs, ws, N, M, GS
        );

        for (int row = 0; row < M; row++) {

            int32_t cpu = 0;

            for (int k = 0; k < GS; k++) {
                int idx = g * GS + k;
                cpu += (int32_t)x[idx]
                     * (int32_t)w[row*N + idx];
            }

            bool match = (gpu[row] == (float)cpu);

            printf("Row %d Group %d | CPU: %d | GPU: %.8g | %s\n",
                   row, g, cpu, gpu[row],
                   match ? "MATCH" : "ERROR");

            if (!match)
                errors++;
        }
    }

    vortex_cleanup();

    printf("\nTotal groups: %d\n", M*N/GS);
    printf("Errors: %d\n", errors);
    printf("%s\n", errors == 0 ? "PASSED!" : "FAILED!");

    return errors != 0;
}

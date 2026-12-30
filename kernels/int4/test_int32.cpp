#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>

extern "C" void vortex_init();
extern "C" void vortex_cleanup();

extern "C" void vortex_matmul_int4(
    float*, const uint32_t*, const uint32_t*,
    const float*, const float*, int, int, int
);

constexpr int M = 4;
constexpr int N = 64;
constexpr int GS = 32;

int main() {
    int x[N], w[M*N];
    uint32_t px[N/8] = {};
    uint32_t pw[M*N/8] = {};

    float xs[N/GS] = {0.1f, 0.05f};
    float ws[M*N/GS];
    float cpu[M] = {};
    float gpu[M] = {};

    srand(42);

    // Generate and pack INT4 inputs
    for (int i = 0; i < N; i++) {
        x[i] = rand() % 15 - 7;
        px[i/8] |= (uint32_t(x[i]) & 15u)
                   << (4*(i%8));
    }

    // Generate and pack INT4 weights
    for (int i = 0; i < M*N; i++) {
        w[i] = rand() % 15 - 7;
        pw[i/8] |= (uint32_t(w[i]) & 15u)
                   << (4*(i%8));
    }

    for (int i = 0; i < M*N/GS; i++)
        ws[i] = 0.01f * (i+1);

    
    vortex_init();
    int errors = 0;

    for (int g = 0; g < N/GS; g++) {

        for (int i = 0; i < N/GS; i++)
            xs[i] = (i == g) ? 1.0f : 0.0f;

        for (int i = 0; i < M*N/GS; i++)
            ws[i] = 1.0f;

        vortex_matmul_int4(
            gpu, px, pw, xs, ws, N, M, GS
        );

        for (int i = 0; i < M; i++) {
            int32_t acc = 0;

            for (int k = 0; k < GS; k++) {
                int j = g*GS + k;
                acc += x[j] * w[i*N+j];
            }

            bool match = (gpu[i] == (float)acc);

            printf("Row %d Group %d | CPU: %d | GPU: %.8f | %s\n",
                   i, g, acc, gpu[i],
                   match ? "MATCH" : "ERROR");

            if (!match) errors++;
        }
    }

    vortex_cleanup();

    printf("\nTotal groups: %d\n", M*N/GS);
    printf("Errors: %d\n", errors);
    printf("%s\n", errors ? "FAILED!" : "PASSED!");

    return errors != 0;
}

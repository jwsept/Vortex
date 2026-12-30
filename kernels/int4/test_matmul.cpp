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

    // CPU reference using unpacked values
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j += GS) {
            int32_t acc = 0;

            for (int k = 0; k < GS; k++)
                acc += x[j+k] * w[i*N+j+k];

            cpu[i] += (float)acc
                      * ws[(i*N+j)/GS]
                      * xs[j/GS];
        }
    }

    // Vortex execution
    vortex_init();

    vortex_matmul_int4(
        gpu, px, pw, xs, ws, N, M, GS
    );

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

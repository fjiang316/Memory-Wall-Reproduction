/*
 * peak_simd.c -- peak FP32 FMA throughput of the CPU cores' own SIMD units (E0).
 *
 * Why this exists: on Apple Silicon, NumPy's BLAS is Apple Accelerate, whose SGEMM runs
 * on the AMX matrix coprocessor, not on the cores' NEON units. llama.cpp's CPU backend
 * (and our other kernels) compute with NEON, so the roofline needs the NEON peak too.
 * On x86 the same code uses AVX2/FMA (8 lanes) and should match OpenBLAS closely.
 *
 * Each thread runs NACC independent FMA chains (enough to hide FMA latency on all
 * pipes) on registers only -- no memory traffic -- and we count 2 FLOPs per lane per FMA.
 *
 *   OMP_NUM_THREADS=4 ./build/peak_simd [seconds]      -> CSV row on stdout
 *
 * Build (macOS): clang -O3 -mcpu=native -Xpreprocessor -fopenmp -lomp ...
 *       (Linux): gcc   -O3 -march=native -fopenmp ...
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
typedef float32x4_t vec;
#define LANES 4
#define VSET(x) vdupq_n_f32(x)
#define VFMA(acc, a, b) acc = vfmaq_f32(acc, a, b)
#define VSUM(v) vaddvq_f32(v)
#define ISA "NEON"
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
typedef __m256 vec;
#define LANES 8
#define VSET(x) _mm256_set1_ps(x)
#define VFMA(acc, a, b) acc = _mm256_fmadd_ps(a, b, acc)
static float VSUM(__m256 v) { float t[8]; _mm256_storeu_ps(t, v); float s = 0; for (int i = 0; i < 8; i++) s += t[i]; return s; }
#define ISA "AVX2-FMA"
#else
#error "needs NEON or AVX2+FMA"
#endif

#define NACC 24
#define INNER 1000

static double now(void) { return omp_get_wtime(); }

int main(int argc, char **argv) {
    double secs = argc > 1 ? atof(argv[1]) : 1.0;
    int nt = omp_get_max_threads();
    double best = 0, total_flops_best = 0;
    for (int trial = 0; trial < 5; trial++) {
        long long iters_total = 0;
        double t0 = now(), t1 = 0;
        float sink = 0;
#pragma omp parallel reduction(+ : iters_total) reduction(+ : sink)
        {
            vec a = VSET(1.0000001f), b = VSET(0.9999999f);
            vec acc[NACC];
            for (int i = 0; i < NACC; i++) acc[i] = VSET((float)i);
            long long it = 0;
            double start = now();
            while (now() - start < secs) {
                for (int k = 0; k < INNER; k++) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < NACC; i++) VFMA(acc[i], a, b);
                }
                it += INNER;
            }
            float s = 0;
            for (int i = 0; i < NACC; i++) s += VSUM(acc[i]);
            sink += s;
            iters_total += it;
        }
        t1 = now();
        double flops = (double)iters_total * NACC * LANES * 2.0;
        double g = flops / (t1 - t0) / 1e9;
        if (g > best) best = g, total_flops_best = flops;
        if (sink == 12345.678f) fprintf(stderr, "%f\n", sink); /* keep results live */
    }
    (void)total_flops_best;
    printf("float32,%d,0,%.2f,%.2f,simd-%s\n", nt, best, best, ISA);
    return 0;
}

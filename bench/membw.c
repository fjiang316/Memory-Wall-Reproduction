/*
 * membw.c -- memory bandwidth microbenchmark for E0 (roofline + cache levels).
 *
 * Two kernels, STREAM-style byte counting (write-allocate traffic NOT counted):
 *   read  : sum += a[i]                 8 bytes / element
 *   triad : a[i] = b[i] + s * c[i]     24 bytes / element
 *
 * The "read" kernel is the closest match to LLM decode, which mostly streams
 * weights from memory. "triad" is the classic STREAM number for comparison.
 *
 * Modes:
 *   membw dram  [MB_per_array] [trials]
 *       Large arrays (default 512 MB each) -> sustained DRAM bandwidth.
 *   membw sweep [min_KB] [max_KB] [trials]
 *       Working-set sweep (total bytes touched) -> L1/L2/L3/DRAM plateaus.
 *
 * Threads come from OMP_NUM_THREADS. Output: CSV on stdout.
 *
 * Build: gcc -O3 -march=native -fopenmp -o build/membw bench/membw.c
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif
#include <stdlib.h>
#include <string.h>

#define ALIGN 64
#define BARRIER() __asm__ volatile("" ::: "memory")

static volatile double sink; /* defeats dead-code elimination */

static double *alloc_array(size_t n) {
    size_t bytes = ((n * sizeof(double) + ALIGN - 1) / ALIGN) * ALIGN;
    double *p = aligned_alloc(ALIGN, bytes);
    if (!p) {
        fprintf(stderr, "allocation of %zu bytes failed\n", bytes);
        exit(1);
    }
    return p;
}

/* First-touch initialization in parallel, with the same static schedule as the
 * kernels, so each thread's pages live where that thread runs. */
static void init_arrays(double *a, double *b, double *c, size_t n) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = 1.0;
        if (b) b[i] = 2.0;
        if (c) c[i] = 0.5;
    }
}

/* Run `reps` passes inside ONE parallel region (no fork/join per pass), so
 * small working sets are not dominated by OpenMP overhead. Each thread always
 * gets the same static chunk, so its data stays in its own caches. */
/* This thread's fixed [lo, hi) slice of n elements. */
static void my_chunk(size_t n, size_t *lo, size_t *hi) {
    size_t nt = (size_t)omp_get_num_threads(), id = (size_t)omp_get_thread_num();
    size_t base = n / nt, rem = n % nt;
    *lo = id * base + (id < rem ? id : rem);
    *hi = *lo + base + (id < rem ? 1 : 0);
}

static double time_read(const double *a, size_t n, long reps) {
    double total = 0.0;
    double t0 = omp_get_wtime();
#pragma omp parallel reduction(+ : total)
    {
        size_t lo, hi;
        my_chunk(n, &lo, &hi);
        for (long r = 0; r < reps; r++) {
            /* 32 independent partial sums -> several SIMD accumulators, so the
             * loop is limited by loads, not by floating-point add latency. */
            size_t i = lo;
            double s = 0.0;
#if defined(__aarch64__) || defined(__arm64__)
            /* clang does not vectorize the generic loop below on Apple M1 (strict FP
             * ordering), which caps it at ~36 GB/s per core at every level of the
             * hierarchy. Explicit NEON: 8 independent 128-bit accumulators. */
            float64x2_t v[8];
            for (int j = 0; j < 8; j++) v[j] = vdupq_n_f64(0.0);
            for (; i + 16 <= hi; i += 16)
                for (int j = 0; j < 8; j++) v[j] = vaddq_f64(v[j], vld1q_f64(a + i + 2 * j));
            for (int j = 0; j < 8; j++) s += vaddvq_f64(v[j]);
#else
            double acc[32] = {0};
            for (; i + 32 <= hi; i += 32)
                for (int j = 0; j < 32; j++) acc[j] += a[i + j];
            for (int j = 0; j < 32; j++) s += acc[j];
#endif
            for (; i < hi; i++) s += a[i];
            total += s;
            BARRIER();
        }
    }
    double t1 = omp_get_wtime();
    sink = total;
    return t1 - t0;
}

static double time_triad(double *a, const double *b, const double *c, size_t n, long reps) {
    double t0 = omp_get_wtime();
#pragma omp parallel
    {
        size_t lo, hi;
        my_chunk(n, &lo, &hi);
        for (long r = 0; r < reps; r++) {
            const double s = 3.0 + (double)r * 1e-9; /* varies per pass */
#pragma omp simd
            for (size_t i = lo; i < hi; i++) a[i] = b[i] + s * c[i];
            BARRIER();
        }
    }
    double t1 = omp_get_wtime();
    sink = a[n / 2];
    return t1 - t0;
}

static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* Measure one kernel at one size; print best and median GB/s over trials. */
static void measure(const char *mode, const char *kernel, size_t ws_bytes, size_t n,
                    double *a, double *b, double *c, int trials, double target_bytes) {
    double bytes_per_pass = strcmp(kernel, "read") == 0 ? 8.0 * n : 24.0 * n;
    long reps = (long)(target_bytes / bytes_per_pass);
    if (reps < 3) reps = 3;

    double *gbps = malloc(sizeof(double) * trials);
    /* warm-up pass (page faults, caches, clock ramp) */
    if (strcmp(kernel, "read") == 0) time_read(a, n, reps);
    else time_triad(a, b, c, n, reps);

    for (int t = 0; t < trials; t++) {
        double sec = strcmp(kernel, "read") == 0 ? time_read(a, n, reps)
                                                 : time_triad(a, b, c, n, reps);
        gbps[t] = bytes_per_pass * reps / sec / 1e9;
    }
    qsort(gbps, trials, sizeof(double), cmp_double);
    double best = gbps[trials - 1];
    double med = gbps[trials / 2];
    printf("%s,%s,%d,%zu,%.3f,%.3f,%.3f,%ld\n", mode, kernel, omp_get_max_threads(),
           ws_bytes, best, med, gbps[0], reps);
    fflush(stdout);
    free(gbps);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s dram [MB_per_array] [trials]\n"
                "       %s sweep [min_KB] [max_KB] [trials]\n",
                argv[0], argv[0]);
        return 1;
    }
    printf("mode,kernel,threads,working_set_bytes,best_GBps,median_GBps,min_GBps,reps\n");

    if (strcmp(argv[1], "dram") == 0) {
        size_t mb = argc > 2 ? strtoull(argv[2], NULL, 10) : 512;
        int trials = argc > 3 ? atoi(argv[3]) : 7;
        size_t n = mb * 1024 * 1024 / sizeof(double);
        double *a = alloc_array(n), *b = alloc_array(n), *c = alloc_array(n);
        init_arrays(a, b, c, n);
        double target = 4.0 * 24.0 * n; /* ~4 passes over all arrays per trial */
        measure("dram", "read", n * 8, n, a, b, c, trials, target);
        measure("dram", "triad", n * 24, n, a, b, c, trials, target);
        free(a); free(b); free(c);
    } else if (strcmp(argv[1], "sweep") == 0) {
        size_t min_kb = argc > 2 ? strtoull(argv[2], NULL, 10) : 16;
        size_t max_kb = argc > 3 ? strtoull(argv[3], NULL, 10) : 1024 * 1024;
        int trials = argc > 4 ? atoi(argv[4]) : 5;
        size_t max_n = max_kb * 1024 / sizeof(double); /* largest single array */
        double *a = alloc_array(max_n), *b = alloc_array(max_n), *c = alloc_array(max_n);
        init_arrays(a, b, c, max_n);
        /* sizes: powers of two and their sqrt(2) midpoints */
        for (double kb = (double)min_kb; kb <= (double)max_kb * 1.0001; kb *= 1.41421356) {
            /* round to a multiple of 4 KB so every thread's slice stays
             * cache-line aligned (odd sizes cause misleading dips) */
            size_t ws = ((size_t)(kb * 1024) / 4096) * 4096;
            if (ws < 4096) ws = 4096;
            /* read: one array = whole working set */
            size_t n_read = ws / sizeof(double);
            /* triad: three arrays share the working set */
            size_t n_triad = ws / (3 * sizeof(double));
            double target = 2e9; /* ~2 GB of traffic per trial */
            if (n_read >= 64) measure("sweep", "read", ws, n_read, a, b, c, trials, target);
            if (n_triad >= 64) measure("sweep", "triad", ws, n_triad, a, b, c, trials, target);
        }
        free(a); free(b); free(c);
    } else {
        fprintf(stderr, "unknown mode %s\n", argv[1]);
        return 1;
    }
    return 0;
}

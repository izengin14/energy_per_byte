/* Variant of the STREAM benchmark (John D. McCalpin, 1991-2013).
 * This is not a STREAM Run Rules submission. It logs every kernel of
 * every iteration and reports the average of those rates. It does not
 * report a best rate.
 *
 * Byte model, per array element of STREAM_TYPE:
 *   Copy, Scale: nominal 2 arrays, write-allocate corrected 3 arrays
 *   Add, Triad:  nominal 3 arrays, write-allocate corrected 4 arrays
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef STREAM_TYPE
#define STREAM_TYPE double
#endif

static STREAM_TYPE *a, *b, *c;
static size_t array_size;
static int ntimes = 1;
static double min_seconds = 4.0;
static const char *out_path = "stream_per_iter.csv";
static int pin_cpu = -1;

static void die(const char *msg)
{
    perror(msg);
    exit(1);
}

static long long mono_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + (long long)ts.tv_nsec;
}

static void pin(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        die("sched_setaffinity");
}

/* Largest cache reported for cpu0, in bytes. 0 if the sysfs nodes are absent. */
static long long largest_cache_bytes(void)
{
    long long best = 0;
    for (int i = 0; i < 8; i++) {
        char path[128];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        long long n = 0;
        char unit = 0;
        if (fscanf(f, "%lld%c", &n, &unit) >= 1) {
            if (unit == 'K' || unit == 'k')
                n *= 1024LL;
            else if (unit == 'M' || unit == 'm')
                n *= 1024LL * 1024LL;
            if (n > best)
                best = n;
        }
        fclose(f);
    }
    return best;
}

static void kernel_once(int which, STREAM_TYPE scalar)
{
    size_t j;
    if (which == 0) {
#pragma omp parallel for
        for (j = 0; j < array_size; j++)
            c[j] = a[j];
    } else if (which == 1) {
#pragma omp parallel for
        for (j = 0; j < array_size; j++)
            b[j] = scalar * c[j];
    } else if (which == 2) {
#pragma omp parallel for
        for (j = 0; j < array_size; j++)
            c[j] = a[j] + b[j];
    } else {
#pragma omp parallel for
        for (j = 0; j < array_size; j++)
            a[j] = b[j] + scalar * c[j];
    }
    asm volatile("" ::: "memory");
}

static void usage(void)
{
    fprintf(stderr,
            "usage: stream_per_iter --ntimes N --array-size N [--min-seconds S]\n"
            "                       [--output path] [--cpu N] [--threads N]\n"
            "Each kernel of each iteration is repeated until it has run for\n"
            "at least --min-seconds. The CSV holds one row per kernel per\n"
            "iteration. The printed rate is the average of those rows.\n");
}

int main(int argc, char **argv)
{
    int threads = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ntimes") && i + 1 < argc)
            ntimes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--array-size") && i + 1 < argc)
            array_size = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-seconds") && i + 1 < argc)
            min_seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--output") && i + 1 < argc)
            out_path = argv[++i];
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc)
            pin_cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else {
            usage();
            return 2;
        }
    }
    if (ntimes < 1 || array_size < 1 || min_seconds <= 0) {
        usage();
        return 2;
    }
    if (pin_cpu >= 0)
        pin(pin_cpu);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    if (posix_memalign((void **)&a, 64, array_size * sizeof(STREAM_TYPE)) ||
        posix_memalign((void **)&b, 64, array_size * sizeof(STREAM_TYPE)) ||
        posix_memalign((void **)&c, 64, array_size * sizeof(STREAM_TYPE)))
        die("posix_memalign");

    long long cache = largest_cache_bytes();
    long long bytes_one = (long long)array_size * (long long)sizeof(STREAM_TYPE);
    printf("based on a variant of the STREAM benchmark code\n");
    printf("array_size=%zu element_bytes=%zu bytes_per_array=%lld\n",
           array_size, sizeof(STREAM_TYPE), bytes_one);
    printf("largest_cache_bytes=%lld\n", cache);
    if (cache > 0 && bytes_one < 4 * cache) {
        printf("warning: one array is smaller than 4 times the largest cache\n");
    }
    printf("ntimes=%d min_seconds=%.3f threads=%d\n", ntimes, min_seconds, threads);
    printf("rates below are averages of per-iteration rows\n");

    size_t j;
#pragma omp parallel for
    for (j = 0; j < array_size; j++) {
        a[j] = 1.0;
        b[j] = 2.0;
        c[j] = 0.0;
    }
#pragma omp parallel for
    for (j = 0; j < array_size; j++)
        a[j] = 2.0 * a[j];

    static const char *names[4] = {"Copy", "Scale", "Add", "Triad"};
    static const int nominal_arrays[4] = {2, 2, 3, 3};
    static const int wa_arrays[4] = {3, 3, 4, 4};
    unsigned long long nominal_pass[4], wa_pass[4];
    for (int which = 0; which < 4; which++) {
        nominal_pass[which] = (unsigned long long)nominal_arrays[which] * (unsigned long long)bytes_one;
        wa_pass[which] = (unsigned long long)wa_arrays[which] * (unsigned long long)bytes_one;
    }

    FILE *csv = fopen(out_path, "w");
    if (!csv)
        die(out_path);
    fprintf(csv, "# variant of STREAM, per-iteration rows, average reported, no best rate\n");
    fprintf(csv, "# nominal arrays: Copy=2 Scale=2 Add=3 Triad=3\n");
    fprintf(csv, "# write-allocate corrected arrays: Copy=3 Scale=3 Add=4 Triad=4\n");
    fprintf(csv, "# array_size=%zu ntimes=%d min_seconds=%.6f element_bytes=%zu\n",
            array_size, ntimes, min_seconds, sizeof(STREAM_TYPE));
    fprintf(csv, "start_ns,end_ns,iteration,kernel,repetitions,bytes_nominal,bytes_per_s_nominal,bytes_wa,bytes_per_s_wa\n");

    double sum_nom[4] = {0, 0, 0, 0};
    double sum_wa[4] = {0, 0, 0, 0};
    STREAM_TYPE scalar = 3.0;
    long long min_ns = (long long)(min_seconds * 1e9);

    for (int k = 0; k < ntimes; k++) {
        for (int which = 0; which < 4; which++) {
            long long reps = 0;
            long long t0 = mono_ns();
            long long t1;
            do {
                kernel_once(which, scalar);
                reps++;
                t1 = mono_ns();
            } while (t1 - t0 < min_ns);
            double dt = (double)(t1 - t0) / 1e9;
            unsigned long long bytes_nom = nominal_pass[which] * (unsigned long long)reps;
            unsigned long long bytes_wa = wa_pass[which] * (unsigned long long)reps;
            double rate_nom = (double)bytes_nom / dt;
            double rate_wa = (double)bytes_wa / dt;
            fprintf(csv, "%lld,%lld,%d,%s,%lld,%llu,%.6f,%llu,%.6f\n",
                    t0, t1, k, names[which], reps,
                    bytes_nom, rate_nom, bytes_wa, rate_wa);
            fflush(csv);
            sum_nom[which] += rate_nom;
            sum_wa[which] += rate_wa;
        }
    }
    fclose(csv);

    printf("average over %d iterations\n", ntimes);
    for (int which = 0; which < 4; which++) {
        printf("average %s bytes_per_s_nominal=%.6f bytes_per_s_wa=%.6f\n",
               names[which], sum_nom[which] / ntimes, sum_wa[which] / ntimes);
    }

    /* One application of each kernel per iteration. Inner repetitions do not
     * change the arrays after the first pass of that kernel. */
    STREAM_TYPE aj = 2.0, bj = 2.0, cj = 0.0;
    for (int k = 0; k < ntimes; k++) {
        cj = aj;
        bj = scalar * cj;
        cj = aj + bj;
        aj = bj + scalar * cj;
    }
    long double a_err = 0, b_err = 0, c_err = 0;
    for (j = 0; j < array_size; j++) {
        a_err += fabsl((long double)a[j] - (long double)aj);
        b_err += fabsl((long double)b[j] - (long double)bj);
        c_err += fabsl((long double)c[j] - (long double)cj);
    }
    a_err /= (long double)array_size;
    b_err /= (long double)array_size;
    c_err /= (long double)array_size;
    double eps = (sizeof(STREAM_TYPE) == 4) ? 1e-6 : 1e-13;
    int bad = 0;
    if (fabsl(a_err / aj) > eps || fabsl(b_err / bj) > eps || fabsl(c_err / cj) > eps)
        bad = 1;
    if (bad) {
        printf("validation failed avg_abs_err a=%Le b=%Le c=%Le\n", a_err, b_err, c_err);
        return 1;
    }
    printf("validation passed\n");
    free(a);
    free(b);
    free(c);
    return 0;
}

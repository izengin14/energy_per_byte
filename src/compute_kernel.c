/* Compute-bound contender. The working set stays in registers.
 * Logged bytes are zero: this process is the no-memory-traffic control.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static void usage(void)
{
    fprintf(stderr,
            "usage: compute_kernel --seconds S [--cpu N] [--output path]\n");
}

int main(int argc, char **argv)
{
    double seconds = 8.0;
    int pin_cpu = -1;
    const char *out_path = "compute_kernel.csv";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
            seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc)
            pin_cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--output") && i + 1 < argc)
            out_path = argv[++i];
        else {
            usage();
            return 2;
        }
    }
    if (seconds <= 0) {
        usage();
        return 2;
    }
    if (pin_cpu >= 0)
        pin(pin_cpu);

    FILE *csv = fopen(out_path, "w");
    if (!csv)
        die(out_path);
    fprintf(csv, "# compute-bound loop, no streaming buffer, bytes are zero\n");
    fprintf(csv, "start_ns,end_ns,iteration,kernel,repetitions,bytes_nominal,bytes_per_s_nominal,bytes_wa,bytes_per_s_wa\n");

    double a = 1.1, b = 1.2, c = 1.3, d = 1.4;
    long long begin = mono_ns();
    long long limit = begin + (long long)(seconds * 1e9);
    long long row_end = begin;
    long long iter = 0;
    while (row_end < limit) {
        long long t0 = mono_ns();
        long long slice = t0 + 1000000000LL;
        if (slice > limit)
            slice = limit;
        long long spins = 0;
        while (mono_ns() < slice) {
            a = a * 0.999999 + b * 0.000001;
            b = b * 0.999999 + c * 0.000001;
            c = c * 0.999999 + d * 0.000001;
            d = d * 0.999999 + a * 0.000001;
            asm volatile("" : "+w"(a), "+w"(b), "+w"(c), "+w"(d));
            spins++;
        }
        row_end = mono_ns();
        fprintf(csv, "%lld,%lld,%lld,compute,%lld,0,0,0,0\n",
                t0, row_end, iter, spins);
        fflush(csv);
        iter++;
    }
    fclose(csv);
    volatile double sink = a + b + c + d;
    (void)sink;
    printf("compute rows=%lld\n", iter);
    return 0;
}

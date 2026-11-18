/* Streaming copy with a calibrated busy-wait between passes.
 *
 * Intensity is the fraction of the uncontended pass rate. A pass is one
 * read of the source buffer and one write of the destination buffer.
 * The busy-wait after each pass is
 *     pass_time * (100 / intensity - 1)
 * measured on this process before the logged region, so 10, 25, 50 and
 * 100 percent are set by that wait rather than by a closed loop.
 *
 * Byte columns follow the STREAM Copy model:
 *   bytes_nominal = 2 buffers
 *   bytes_wa      = 3 buffers (the extra buffer is a write-allocate read)
 * With --stnp the stores are stnp and bytes_wa stays 2 buffers: that is
 * the byte model for a non-temporal store, not a measured bus count.
 * stnp is a hint.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int pin_cpu = -1;
static int intensity = 100;
static int use_stnp = 0;
static double seconds = 8.0;
static size_t buf_bytes = 256ull << 20;
static const char *out_path = "bw_kernel.csv";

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

static void copy_temporal(char *dst, const char *src, size_t n)
{
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        asm volatile(
            "ldp q0, q1, [%[s]]\n\t"
            "stp q0, q1, [%[d]]\n\t"
            :
            : [s] "r"(src + i), [d] "r"(dst + i)
            : "q0", "q1", "memory");
    }
    if (i < n)
        memcpy(dst + i, src + i, n - i);
}

static void copy_nontemporal(char *dst, const char *src, size_t n)
{
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        asm volatile(
            "ldnp q0, q1, [%[s]]\n\t"
            "stnp q0, q1, [%[d]]\n\t"
            :
            : [s] "r"(src + i), [d] "r"(dst + i)
            : "q0", "q1", "memory");
    }
    if (i < n)
        memcpy(dst + i, src + i, n - i);
}

static void busy_until(long long deadline)
{
    while (mono_ns() < deadline)
        asm volatile("" ::: "memory");
}

static void usage(void)
{
    fprintf(stderr,
            "usage: bw_kernel --intensity 0..100 [--seconds S] [--bytes N]\n"
            "                 [--cpu N] [--stnp] [--output path]\n");
}

int main(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--intensity") && i + 1 < argc)
            intensity = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
            seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--bytes") && i + 1 < argc)
            buf_bytes = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc)
            pin_cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stnp"))
            use_stnp = 1;
        else if (!strcmp(argv[i], "--output") && i + 1 < argc)
            out_path = argv[++i];
        else {
            usage();
            return 2;
        }
    }
    if (intensity < 0 || intensity > 100 || seconds <= 0 || buf_bytes < 4096) {
        usage();
        return 2;
    }
    buf_bytes &= ~(size_t)63;
    if (pin_cpu >= 0)
        pin(pin_cpu);

    long long cache = largest_cache_bytes();
    if (cache > 0 && (long long)buf_bytes < 8 * cache) {
        fprintf(stderr,
                "buffer %zu bytes is not much larger than the largest cache %lld; refusing\n",
                buf_bytes, cache);
        return 2;
    }

    char *src = NULL, *dst = NULL;
    if (posix_memalign((void **)&src, 64, buf_bytes) ||
        posix_memalign((void **)&dst, 64, buf_bytes))
        die("posix_memalign");
    memset(src, 1, buf_bytes);
    memset(dst, 2, buf_bytes);

    void (*copy_fn)(char *, const char *, size_t) =
        use_stnp ? copy_nontemporal : copy_temporal;

    /* Uncontended calibration. Not written as a result row. */
    const int cal_passes = 4;
    long long c0 = mono_ns();
    for (int i = 0; i < cal_passes; i++)
        copy_fn(dst, src, buf_bytes);
    long long c1 = mono_ns();
    double pass_s = (double)(c1 - c0) / 1e9 / (double)cal_passes;
    if (pass_s < 1e-9)
        pass_s = 1e-9;
    double wait_s = 0.0;
    if (intensity == 0)
        wait_s = pass_s;
    else if (intensity < 100)
        wait_s = pass_s * (100.0 / (double)intensity - 1.0);
    long long wait_ns = (long long)(wait_s * 1e9);

    unsigned long long nominal = 2ull * (unsigned long long)buf_bytes;
    unsigned long long wa = use_stnp ? nominal : 3ull * (unsigned long long)buf_bytes;

    FILE *csv = fopen(out_path, "w");
    if (!csv)
        die(out_path);
    fprintf(csv, "# streaming copy, calibrated busy-wait between passes\n");
    fprintf(csv, "# intensity_percent=%d stnp=%d buffer_bytes=%zu\n",
            intensity, use_stnp, buf_bytes);
    fprintf(csv, "# calibrated_pass_seconds=%.9f busy_wait_seconds=%.9f\n",
            pass_s, wait_s);
    fprintf(csv, "# bytes_nominal is 2 buffers; bytes_wa is 3 buffers, or 2 with --stnp\n");
    fprintf(csv, "# --stnp uses stnp; bytes_wa is the byte model, not a measured bus count\n");
    fprintf(csv, "# largest_cache_bytes=%lld\n", cache);
    fprintf(csv, "start_ns,end_ns,iteration,kernel,repetitions,bytes_nominal,bytes_per_s_nominal,bytes_wa,bytes_per_s_wa\n");

    long long begin = mono_ns();
    long long limit = begin + (long long)(seconds * 1e9);
    long long iter = 0;
    double sum_nom = 0, sum_wa = 0;
    while (mono_ns() < limit) {
        long long t0 = mono_ns();
        if (intensity > 0)
            copy_fn(dst, src, buf_bytes);
        long long after = mono_ns();
        if (wait_ns > 0)
            busy_until(after + wait_ns);
        long long t1 = mono_ns();
        double dt = (double)(t1 - t0) / 1e9;
        unsigned long long bnom = (intensity > 0) ? nominal : 0;
        unsigned long long bwa = (intensity > 0) ? wa : 0;
        double rnom = dt > 0 ? (double)bnom / dt : 0;
        double rwa = dt > 0 ? (double)bwa / dt : 0;
        fprintf(csv, "%lld,%lld,%lld,%s,1,%llu,%.6f,%llu,%.6f\n",
                t0, t1, iter, use_stnp ? "copy_stnp" : "copy",
                bnom, rnom, bwa, rwa);
        fflush(csv);
        sum_nom += rnom;
        sum_wa += rwa;
        iter++;
    }
    fflush(csv);
    fclose(csv);
    /* Keep the destination live so the copies cannot be removed. */
    volatile char sink = dst[buf_bytes / 2];
    (void)sink;
    if (iter > 0) {
        printf("average copy bytes_per_s_nominal=%.6f bytes_per_s_wa=%.6f passes=%lld\n",
               sum_nom / (double)iter, sum_wa / (double)iter, iter);
    }
    printf("calibrated_pass_seconds=%.9f busy_wait_seconds=%.9f intensity=%d\n",
           pass_s, wait_s, intensity);
    free(src);
    free(dst);
    return 0;
}

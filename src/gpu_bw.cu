/* Graphics-processor streaming copy.
 *
 * Two device buffers, each much larger than the level-2 cache. Threads
 * walk the buffer with a grid stride so accesses are coalesced. Intensity
 * is a host busy-wait between passes, calibrated on this process:
 *     wait = pass_time * (100 / intensity - 1)
 * so 100 percent is back-to-back passes.
 *
 * Byte columns follow the copy model used by the processor kernel:
 *   bytes_nominal = 2 buffers (explicit read and explicit write)
 *   bytes_wa      = 3 buffers (an extra write-allocate read)
 * bytes_wa is that model, not a measured bus count.
 *
 * Timestamps are CLOCK_MONOTONIC on the host, taken around the
 * synchronized pass and the wait.
 */
#include <cuda_runtime.h>
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int pin_cpu = -1;
static int intensity = 100;
static double seconds = 16.0;
static size_t buf_bytes = 256ull << 20;
static const char *out_path = "gpu_bw.csv";

static void die(const char *msg)
{
    perror(msg);
    exit(1);
}

static void check(cudaError_t err, const char *what)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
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

static void busy_until(long long deadline)
{
    while (mono_ns() < deadline)
        asm volatile("" ::: "memory");
}

__global__ void copy_stride(const double4 *__restrict__ src,
                            double4 *__restrict__ dst,
                            size_t n4)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride)
        dst[i] = src[i];
}

static void usage(void)
{
    fprintf(stderr,
            "usage: gpu_bw --intensity 0..100 [--seconds S] [--bytes N]\n"
            "              [--cpu N] [--output path]\n");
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
    buf_bytes &= ~(size_t)255;
    if (pin_cpu >= 0)
        pin(pin_cpu);

    int l2 = 0;
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0), "l2");
    if (l2 > 0 && (long long)buf_bytes < 8LL * (long long)l2) {
        fprintf(stderr,
                "buffer %zu bytes is not much larger than the level-2 cache %d; refusing\n",
                buf_bytes, l2);
        return 2;
    }

    int sms = 1;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
    const int threads = 256;
    int blocks = sms * 8;
    if (blocks < 1)
        blocks = 1;

    double4 *src = NULL;
    double4 *dst = NULL;
    check(cudaMalloc(&src, buf_bytes), "cudaMalloc src");
    check(cudaMalloc(&dst, buf_bytes), "cudaMalloc dst");
    check(cudaMemset(src, 1, buf_bytes), "memset src");
    check(cudaMemset(dst, 2, buf_bytes), "memset dst");
    size_t n4 = buf_bytes / sizeof(double4);

    const int cal_passes = 3;
    long long c0 = mono_ns();
    for (int i = 0; i < cal_passes; i++) {
        copy_stride<<<blocks, threads>>>(src, dst, n4);
        check(cudaDeviceSynchronize(), "calibrate");
    }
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
    unsigned long long wa = 3ull * (unsigned long long)buf_bytes;

    FILE *csv = fopen(out_path, "w");
    if (!csv)
        die(out_path);
    fprintf(csv, "# graphics processor streaming copy, host busy-wait between passes\n");
    fprintf(csv, "# intensity_percent=%d buffer_bytes=%zu level2_cache_bytes=%d\n",
            intensity, buf_bytes, l2);
    fprintf(csv, "# calibrated_pass_seconds=%.9f busy_wait_seconds=%.9f\n", pass_s, wait_s);
    fprintf(csv, "# bytes_nominal is 2 buffers; bytes_wa is 3 buffers (write-allocate model, not a measured bus count)\n");
    fprintf(csv, "start_ns,end_ns,iteration,kernel,repetitions,bytes_nominal,bytes_per_s_nominal,bytes_wa,bytes_per_s_wa\n");

    long long begin = mono_ns();
    long long limit = begin + (long long)(seconds * 1e9);
    long long iter = 0;
    double sum_nom = 0.0;
    while (mono_ns() < limit) {
        long long t0 = mono_ns();
        if (intensity > 0) {
            copy_stride<<<blocks, threads>>>(src, dst, n4);
            check(cudaGetLastError(), "launch");
            check(cudaDeviceSynchronize(), "sync");
        }
        long long after = mono_ns();
        if (wait_ns > 0)
            busy_until(after + wait_ns);
        long long t1 = mono_ns();
        double dt = (double)(t1 - t0) / 1e9;
        unsigned long long bnom = (intensity > 0) ? nominal : 0;
        unsigned long long bwa = (intensity > 0) ? wa : 0;
        double rnom = dt > 0 ? (double)bnom / dt : 0;
        double rwa = dt > 0 ? (double)bwa / dt : 0;
        fprintf(csv, "%lld,%lld,%lld,gpu_copy,1,%llu,%.6f,%llu,%.6f\n",
                t0, t1, iter, bnom, rnom, bwa, rwa);
        fflush(csv);
        sum_nom += rnom;
        iter++;
    }
    fflush(csv);
    fclose(csv);
    if (iter > 0)
        printf("average gpu_copy bytes_per_s_nominal=%.6f passes=%lld\n",
               sum_nom / (double)iter, iter);
    printf("calibrated_pass_seconds=%.9f busy_wait_seconds=%.9f intensity=%d level2_cache_bytes=%d\n",
           pass_s, wait_s, intensity, l2);
    cudaFree(src);
    cudaFree(dst);
    return 0;
}

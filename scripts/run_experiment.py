#!/usr/bin/env python3
"""Randomized energy-per-byte campaign.

Conditions, each repeated --reps times (default 5), order shuffled:
  idle
  victim alone (STREAM variant)
  contender alone at 10, 25, 50 and 100 percent
  victim plus contender at each of those intensities
  victim plus a compute-bound contender

The victim and the contender are pinned to different cores with taskset.
Between runs the memory-rail power has to come back to the idle baseline.
Temperature is recorded with every run.
"""
import argparse
import os
import random
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture_hwmon
import capture_run
from emc_bandwidth import (
    EMC_LOCK_PATH,
    MC_ALL_PATH,
    TRANSFERS_PER_CLOCK,
    assert_peak_formula,
    classify_hz,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM = os.path.join(ROOT, "stream_per_iter")
BW = os.path.join(ROOT, "bw_kernel")
COMPUTE = os.path.join(ROOT, "compute_kernel")
GPU = os.path.join(ROOT, "gpu_bw")
# Steady-state rule for a condition: the kernels themselves must cover the
# 2 s that analysis drops plus at least 10 s that analysis keeps.
MIN_ACTIVE_SECONDS = 12.0
# INA3221 shunt LSB. Datasheet SBOS576.
SHUNT_LSB_VOLTS = 40e-6


def read_temps():
    return capture_run.read_temps()


def measure_vddq(seconds):
    sampler = capture_hwmon.RailSampler()
    try:
        watts = []
        buses = []
        shunt = None
        channel = sampler.vddq_channel()
        if channel is None:
            raise SystemExit("VDDQ channel not found on INA3221")
        shunt = channel["r"]
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            reading = sampler.vddq_reading()
            if reading is None:
                break
            w, bus_mv, shunt = reading
            if w == w:
                watts.append(w)
            if bus_mv == bus_mv:
                buses.append(bus_mv)
            time.sleep(0.02)
        return watts, buses, shunt
    finally:
        sampler.close()


def lsb_watts(bus_mv, shunt_uohm):
    if not shunt_uohm or not bus_mv:
        return 0.0
    amps = SHUNT_LSB_VOLTS / (float(shunt_uohm) * 1e-6)
    return amps * (float(bus_mv) / 1000.0)


def quiet_baseline(timeout):
    """Two consecutive quiet windows after the inspection load.

    The standard deviation is taken from the quiet window, not from the
    cooldown transient, so the later settle limit is not loosened by that slope.
    """
    started = time.monotonic()
    previous = None
    last = None
    while True:
        watts, buses, shunt = measure_vddq(4.0)
        if len(watts) < 2:
            raise SystemExit("no VDDQ samples while measuring the idle baseline")
        mean = statistics.fmean(watts)
        std = statistics.pstdev(watts)
        floor = lsb_watts(statistics.fmean(buses) if buses else 0.0, shunt)
        agree = previous is not None and abs(mean - previous) <= max(2.0 * floor, 0.02)
        quiet = std <= max(2.0 * floor, 0.05)
        print("baseline window %.4f W pstdev %.4f W" % (mean, std), flush=True)
        if agree and quiet:
            return watts, buses, shunt
        previous = mean
        if time.monotonic() - started > timeout:
            print(
                "LOUD: memory rail did not become quiet before the baseline was taken "
                "(last window %.4f W)" % mean,
                file=sys.stderr,
            )
            return watts, buses, shunt


def wait_settled(baseline_mean, baseline_std, floor_w, timeout, log):
    started = time.monotonic()
    last = None
    while True:
        watts, buses, shunt = measure_vddq(3.0)
        if not watts:
            raise SystemExit("no VDDQ samples while waiting for the rail to settle")
        mean = statistics.fmean(watts)
        floor = max(floor_w, lsb_watts(statistics.fmean(buses) if buses else 0, shunt))
        limit = baseline_mean + max(3.0 * baseline_std, floor)
        last = mean
        temps = read_temps()
        log.write("settle t=%.1f power_W=%.6f limit_W=%.6f\n" % (
            time.monotonic() - started, mean, limit))
        for kind, raw in temps:
            log.write("settle_temperature %s %s\n" % (kind, raw))
        log.flush()
        if mean <= limit:
            return mean, time.monotonic() - started, True
        if time.monotonic() - started > timeout:
            print(
                "LOUD: memory-rail power did not return to the idle baseline "
                "(baseline %.6f W, now %.6f W, limit %.6f W)"
                % (baseline_mean, mean, limit),
                file=sys.stderr,
            )
            return mean, time.monotonic() - started, False


def inspect_emc(campaign):
    peak = assert_peak_formula()
    hz = int(open(EMC_LOCK_PATH).read().strip())
    kind, transfers = classify_hz(hz)
    proc = subprocess.Popen(
        ["tegrastats", "--interval", "100"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    deadline = time.monotonic() + 1.2
    while time.monotonic() < deadline and len(lines) < 8:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line.rstrip("\n"))
    capture_run.stop_process(proc)
    idle_note = os.path.join(campaign, "inspection_idle_tegrastats.txt")
    with open(idle_note, "w") as handle:
        handle.write("# emc_lock_path=%s\n" % EMC_LOCK_PATH)
        handle.write("# emc_lock_hz=%d\n" % hz)
        for line in lines:
            handle.write(line + "\n")
    freq_fields = []
    for line in lines:
        match = capture_run.EMC_RE.search(line)
        if match and match.group(2):
            freq_fields.append(float(match.group(2)))
    print("peak formula at 3200 MHz and 100 percent: %.6f byte/s" % peak)
    print("idle tegrastats lines: %d" % len(lines))
    if lines:
        match = capture_run.EMC_RE.search(lines[-1])
        print("idle EMC field: %s" % (match.group(0) if match else "not found"))
    else:
        print("idle EMC field: tegrastats produced no line")
    if freq_fields:
        print("idle tegrastats frequency MHz: %s" % freq_fields)
        kind_t, transfers_t = classify_hz(freq_fields[-1] * 1e6)
        # tegrastats prints MHz. classify_hz expects Hz, so the value was scaled.
        kind, transfers = kind_t, transfers_t
        source = "tegrastats EMC_FREQ frequency"
    else:
        print("idle tegrastats did not include a frequency, so the lock file is used")
        print("lock file %s = %d Hz (%.3f MHz)" % (EMC_LOCK_PATH, hz, hz / 1e6))
        source = "EMC lock file"
    if kind == "clock":
        print("%s looks like a clock (about 3200), not a data rate (about 6400)" % source)
        print("TRANSFERS_PER_CLOCK = %d" % transfers)
    else:
        print("%s looks like a data rate (about 6400), not a clock (about 3200)" % source)
        print("TRANSFERS_PER_CLOCK = %d" % transfers)
    # Short load so the saved inspection shows whether tegrastats stays at
    # 0 percent while the activity file moves. Not an experimental result.
    load_path = os.path.join(campaign, "inspection_load.txt")
    bw_out = os.path.join(campaign, "inspection_bw.csv")
    load = subprocess.Popen(
        ["taskset", "-c", "4", BW, "--intensity", "100", "--seconds", "3",
         "--bytes", str(64 << 20), "--cpu", "4", "--output", bw_out],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    samples = []
    tegra = subprocess.Popen(
        ["tegrastats", "--interval", "100"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    while load.poll() is None:
        try:
            mc = open(MC_ALL_PATH).read().strip()
        except OSError:
            mc = ""
        try:
            lock = open(EMC_LOCK_PATH).read().strip()
        except OSError:
            lock = ""
        line = tegra.stdout.readline().rstrip("\n") if tegra.stdout else ""
        samples.append((time.monotonic_ns(), lock, mc, line))
    capture_run.stop_process(tegra)
    load.wait()
    with open(load_path, "w") as handle:
        handle.write("mono_ns,emc_hz,mc_all,tegrastats\n")
        for ts, lock, mc, line in samples:
            handle.write("%d,%s,%s,%s\n" % (ts, lock, mc, line.replace(",", " ")))
    decision = os.path.join(campaign, "emc_decision.txt")
    with open(decision, "w") as handle:
        handle.write("source=%s\n" % source)
        handle.write("kind=%s\n" % kind)
        handle.write("TRANSFERS_PER_CLOCK=%d\n" % transfers)
        handle.write("named_constant_for_a_clock=%d\n" % TRANSFERS_PER_CLOCK)
        handle.write("emc_lock_hz=%d\n" % hz)
        handle.write("peak_byte_per_s=%.6f\n" % peak)
    return kind, transfers


def job_fields(condition, rep, kind="none", cores=0, intensity=None, gpu=0):
    return {
        "condition": condition,
        "intensity": intensity,
        "rep": rep,
        "kind": kind,
        "cores": cores,
        "gpu": gpu,
    }


def build_jobs(reps, intensities):
    jobs = []
    for rep in range(reps):
        jobs.append(job_fields("idle", rep))
        jobs.append(job_fields("victim", rep))
        for pct in intensities:
            jobs.append(job_fields("contender", rep, kind="cpu", cores=1, intensity=pct))
            jobs.append(job_fields("both", rep, kind="cpu", cores=1, intensity=pct))
        jobs.append(job_fields("compute_control", rep, kind="compute", cores=1))
    return jobs


def build_saturation_jobs(reps, cpu_counts):
    """Victim on one core. Contenders are extra cores, the graphics processor, or both."""
    jobs = []
    for rep in range(reps):
        jobs.append(job_fields("idle", rep))
        jobs.append(job_fields("victim", rep))
        jobs.append(job_fields("compute_control", rep, kind="compute", cores=1, intensity=100))
        jobs.append(job_fields("contender", rep, kind="compute", cores=1, intensity=100))
        for ncores in cpu_counts:
            jobs.append(job_fields("contender", rep, kind="cpu", cores=ncores, intensity=100))
            jobs.append(job_fields("both", rep, kind="cpu", cores=ncores, intensity=100))
        jobs.append(job_fields("contender", rep, kind="gpu", cores=0, intensity=100, gpu=1))
        jobs.append(job_fields("both", rep, kind="gpu", cores=0, intensity=100, gpu=1))
        jobs.append(job_fields("contender", rep, kind="cpu_gpu", cores=max(cpu_counts), intensity=100, gpu=1))
        jobs.append(job_fields("both", rep, kind="cpu_gpu", cores=max(cpu_counts), intensity=100, gpu=1))
    return jobs


def cores_for_contenders(ncores, victim_core):
    pool = [core for core in range(12) if core != victim_core]
    pool.sort(reverse=True)
    if ncores > len(pool):
        raise SystemExit("only %d cores are free of the victim" % len(pool))
    return pool[:ncores]


def capture_cores_for(used, victim_core):
    spare = [core for core in range(12) if core != victim_core and core not in used]
    if spare:
        return spare[:3]
    return [sorted(used)[0]]


def argv_for(job, args, run_dir, capture_cores):
    victim_s = args.ntimes * 4 * args.min_seconds
    contender_s = victim_s + 8.0
    stream = [
        "taskset", "-c", str(args.victim_core),
        STREAM,
        "--ntimes", str(args.ntimes),
        "--array-size", str(args.array_size),
        "--min-seconds", str(args.min_seconds),
        "--threads", "1",
        "--cpu", str(args.victim_core),
        "--output", os.path.join(run_dir, "victim.csv"),
    ]
    host_core = capture_cores[0]

    def bw(core, pct, seconds, path):
        cmd = [
            "taskset", "-c", str(core),
            BW,
            "--intensity", str(pct),
            "--seconds", str(seconds),
            "--bytes", str(args.buffer_bytes),
            "--cpu", str(core),
            "--output", path,
        ]
        if args.stnp:
            cmd.append("--stnp")
        return cmd

    def gpu(seconds, path):
        return [
            "taskset", "-c", str(host_core),
            GPU,
            "--intensity", str(job["intensity"] if job["intensity"] is not None else 100),
            "--seconds", str(seconds),
            "--bytes", str(args.gpu_bytes),
            "--cpu", str(host_core),
            "--output", path,
        ]

    def compute(core, seconds, path):
        return [
            "taskset", "-c", str(core),
            COMPUTE,
            "--seconds", str(seconds),
            "--cpu", str(core),
            "--output", path,
        ]

    cond = job["condition"]
    if cond == "idle":
        return None, None, victim_s, []
    if cond == "victim":
        return stream, None, None, []
    pct = 100 if job["intensity"] is None else job["intensity"]
    seconds = contender_s if cond in ("both", "compute_control") else victim_s
    commands = []
    used = []
    if job["kind"] in ("cpu", "cpu_gpu"):
        used = cores_for_contenders(job["cores"], args.victim_core)
        for core in used:
            commands.append(bw(
                core, pct, seconds,
                os.path.join(run_dir, "contender_cpu_%d.csv" % core)))
    if job["kind"] == "compute":
        used = cores_for_contenders(1, args.victim_core)
        commands.append(compute(
            used[0], seconds, os.path.join(run_dir, "contender_compute.csv")))
    if job["gpu"]:
        commands.append(gpu(seconds, os.path.join(run_dir, "contender_gpu.csv")))
    if cond == "compute_control":
        return stream, commands, None, used
    if cond == "contender":
        return None, commands, None, used
    if cond == "both":
        return stream, commands, None, used
    raise SystemExit("unknown condition %s" % cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", choices=("saturation", "intensity"), default="saturation")
    ap.add_argument("--cpu-counts", default="1,2,4,8,11")
    ap.add_argument("--ntimes", type=int, default=1)
    ap.add_argument("--array-size", type=int, default=20000000)
    ap.add_argument("--min-seconds", type=float, default=4.0)
    ap.add_argument("--buffer-bytes", type=int, default=256 << 20)
    ap.add_argument("--gpu-bytes", type=int, default=512 << 20)
    ap.add_argument("--intensities", default="10,25,50,100")
    ap.add_argument("--victim-core", type=int, default=0)
    ap.add_argument("--contender-core", type=int, default=4)
    ap.add_argument("--capture-cores", default="")
    ap.add_argument("--settle-timeout", type=float, default=300.0)
    ap.add_argument("--stnp", action="store_true")
    args = ap.parse_args()
    if args.reps < 1:
        raise SystemExit("--reps must be at least 1")
    active = args.ntimes * 4 * args.min_seconds
    if active < MIN_ACTIVE_SECONDS:
        raise SystemExit(
            "kernel time is %.1f s; it must cover at least %.0f s so analysis can drop 2 s and keep 10 s"
            % (active, MIN_ACTIVE_SECONDS)
        )
    intensities = [int(x) for x in args.intensities.split(",") if x.strip()]
    for pct in intensities:
        if pct < 1 or pct > 100:
            raise SystemExit("intensity out of range: %s" % pct)
    cpu_counts = [int(x) for x in args.cpu_counts.split(",") if x.strip()]
    binaries = [STREAM, BW, COMPUTE]
    if args.mode == "saturation":
        binaries.append(GPU)
    for binary in binaries:
        if not os.access(binary, os.X_OK):
            raise SystemExit("missing binary %s (run make)" % binary)

    os.makedirs(args.outdir, exist_ok=True)
    kind, transfers = inspect_emc(args.outdir)
    print("inspection done: kind=%s TRANSFERS_PER_CLOCK=%d" % (kind, transfers))

    print("waiting until the memory rail is quiet after the inspection load")
    base_w, base_bus, base_shunt = quiet_baseline(args.settle_timeout)
    if len(base_w) < 2:
        raise SystemExit("not enough idle VDDQ samples to form a baseline")
    baseline = statistics.fmean(base_w)
    baseline_std = statistics.pstdev(base_w)
    floor = lsb_watts(statistics.fmean(base_bus) if base_bus else 0, base_shunt)
    with open(os.path.join(args.outdir, "idle_baseline.txt"), "w") as handle:
        handle.write("vddq_power_W_mean=%.8f\n" % baseline)
        handle.write("vddq_power_W_pstdev=%.8f\n" % baseline_std)
        handle.write("samples=%d\n" % len(base_w))
        handle.write("shunt_uohm=%s\n" % base_shunt)
        handle.write("one_count_W=%.8f\n" % floor)
        for kind_t, raw in read_temps():
            handle.write("temperature %s %s\n" % (kind_t, raw))
    print("idle VDDQ %.4f W (pstdev %.4f, one count %.4f W)" % (baseline, baseline_std, floor))

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1 << 30)
    rng = random.Random(seed)
    if args.mode == "saturation":
        jobs = build_saturation_jobs(args.reps, cpu_counts)
    else:
        jobs = build_jobs(args.reps, intensities)
    rng.shuffle(jobs)
    order_path = os.path.join(args.outdir, "order.csv")
    with open(order_path, "w") as handle:
        handle.write("index,condition,contender_kind,contender_cores,gpu,intensity_percent,repetition,seed\n")
        for i, job in enumerate(jobs):
            inten = "" if job["intensity"] is None else str(job["intensity"])
            handle.write("%d,%s,%s,%d,%d,%s,%d,%d\n" % (
                i, job["condition"], job["kind"], job["cores"], job["gpu"], inten, job["rep"], seed))
    print("mode=%s seed=%d runs=%d active_seconds=%.1f" % (args.mode, seed, len(jobs), active))

    fixed_capture = tuple(int(x) for x in args.capture_cores.split(",") if x.strip())
    settle_log_path = os.path.join(args.outdir, "settle.txt")
    with open(settle_log_path, "w") as settle_log:
        for index, job in enumerate(jobs):
            inten = "na" if job["intensity"] is None else str(job["intensity"])
            name = "%03d_%s_%s_c%d_g%d_%s_rep%d" % (
                index, job["condition"], job["kind"], job["cores"], job["gpu"], inten, job["rep"])
            run_dir = os.path.join(args.outdir, "runs", name)
            os.makedirs(run_dir, exist_ok=True)
            print("settle before %s" % name, flush=True)
            power_now, waited, settled = wait_settled(
                baseline, baseline_std, floor, args.settle_timeout, settle_log)
            with open(os.path.join(run_dir, "settle.txt"), "w") as handle:
                handle.write("settled=%s\n" % int(settled))
                handle.write("wait_s=%.3f\n" % waited)
                handle.write("vddq_power_W=%.8f\n" % power_now)
                handle.write("baseline_W=%.8f\n" % baseline)
                for kind_t, raw in read_temps():
                    handle.write("temperature %s %s\n" % (kind_t, raw))
            if not settled:
                raise SystemExit(2)
            # Capture cores depend on which cores the contenders take.
            if job["kind"] in ("cpu", "cpu_gpu") and job["cores"]:
                used = cores_for_contenders(job["cores"], args.victim_core)
            elif job["kind"] == "compute":
                used = cores_for_contenders(1, args.victim_core)
            else:
                used = []
            capture_cores = fixed_capture or tuple(capture_cores_for(used, args.victim_core))
            shared = sorted(set(capture_cores) & set(used))
            victim, contender, idle_s, _used = argv_for(job, args, run_dir, capture_cores)
            with open(os.path.join(run_dir, "meta.txt"), "w") as handle:
                handle.write("condition=%s\n" % job["condition"])
                handle.write("contender_kind=%s\n" % job["kind"])
                handle.write("contender_cores=%d\n" % job["cores"])
                handle.write("gpu=%d\n" % job["gpu"])
                handle.write("intensity_percent=%s\n" % inten)
                handle.write("repetition=%d\n" % job["rep"])
                handle.write("victim_core=%d\n" % args.victim_core)
                handle.write("contender_core_list=%s\n" % " ".join(str(c) for c in used))
                handle.write("capture_cores=%s\n" % " ".join(str(c) for c in capture_cores))
                handle.write("capture_shares_contender_core=%s\n" % " ".join(str(c) for c in shared))
                handle.write("victim_argv=%s\n" % (victim or ""))
                handle.write("contender_argv=%s\n" % (contender or ""))
                handle.write("seed=%d\n" % seed)
                handle.write("mode=%s\n" % args.mode)
            print("run %s capture_cores=%s" % (name, capture_cores), flush=True)
            result = capture_run.run(
                run_dir,
                victim=victim,
                contender=contender,
                idle_seconds=idle_s,
                capture_cores=capture_cores,
                tegrastats_interval_ms=1,
                env_extra={"OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "true"},
                victim_log=os.path.join(run_dir, "victim_stdout.txt"),
                contender_log=os.path.join(run_dir, "contender_stdout.txt"),
            )
            with open(os.path.join(run_dir, "meta.txt"), "a") as handle:
                handle.write("capture_ok=%s\n" % int(result["ok"]))
                handle.write("emc_hz=%s\n" % " ".join(str(v) for v in result.get("emc_hz", [])))
            if not result["ok"]:
                print("stopping: " + result.get("message", "EMC lock failed"), file=sys.stderr)
                raise SystemExit(2)
    print("campaign complete: %s" % args.outdir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Energy per byte from a campaign directory of raw CSVs.

Nothing here is an expected result. Rates, power, and confidence
intervals are computed from the files under the campaign directory.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emc_bandwidth import (
    TRANSFERS_PER_CLOCK,
    assert_peak_formula,
    bandwidth_bytes_per_s,
    classify_hz,
    utilization_fraction_from_mc_all,
)

try:
    from scipy import stats
except ImportError:
    stats = None


def load_table(path):
    header = None
    rows = []
    comments = []
    if not os.path.exists(path):
        return comments, header, rows
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                comments.append(line[1:].strip())
                continue
            parts = line.split(",")
            if header is None:
                header = parts
                continue
            if len(parts) < len(header):
                parts = parts + [""] * (len(header) - len(parts))
            rows.append(parts[: len(header)])
    return comments, header, rows


def col(header, name):
    if header is None or name not in header:
        return None
    return header.index(name)


def fnum(text):
    if text is None or text == "" or text.lower() == "nan":
        return float("nan")
    return float(text)


def mean_ci(values):
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(np.mean(arr))
    if n < 2 or stats is None:
        return mean, float("nan"), float("nan"), n
    se = float(stats.sem(arr, ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    return mean, mean - half, mean + half, n


def vddq_column(header):
    if not header:
        return None
    for name in header:
        upper = name.upper()
        if "VDDQ" in upper and name.endswith("_W"):
            return name
    return None


def samples_in(times, values, windows):
    if not windows:
        return np.asarray([]), np.asarray([])
    mask = np.zeros(len(times), dtype=bool)
    for start, end in windows:
        mask |= (times >= start) & (times <= end)
    return times[mask], values[mask]


def read_power(path):
    _c, header, rows = load_table(path)
    name = vddq_column(header)
    if name is None:
        return None, np.asarray([]), np.asarray([])
    ti = col(header, "mono_ns")
    pi = header.index(name)
    t, v = [], []
    for row in rows:
        t.append(int(row[ti]))
        v.append(fnum(row[pi]))
    return name, np.asarray(t, dtype=np.int64), np.asarray(v, dtype=float)


def read_emc(path):
    _c, header, rows = load_table(path)
    if not header:
        return []
    ti, hi, mi = col(header, "mono_ns"), col(header, "emc_hz"), col(header, "mc_all")
    out = []
    for row in rows:
        out.append((int(row[ti]), int(float(row[hi])), row[mi]))
    return out


def read_tegrastats(path):
    _c, header, rows = load_table(path)
    if not header:
        return []
    ti = col(header, "mono_ns")
    ui = col(header, "utilization_percent")
    fi = col(header, "frequency_mhz")
    out = []
    for row in rows:
        freq = row[fi].strip()
        util = row[ui].strip()
        out.append((int(row[ti]), util, freq))
    return out


def read_kernels(path):
    _c, header, rows = load_table(path)
    if not header:
        return []
    need = ["start_ns", "end_ns", "kernel", "bytes_nominal", "bytes_per_s_nominal", "bytes_wa", "bytes_per_s_wa"]
    if any(col(header, n) is None for n in need):
        return []
    out = []
    for row in rows:
        try:
            start = int(row[col(header, "start_ns")])
            end = int(row[col(header, "end_ns")])
        except ValueError:
            continue
        out.append({
            "start": start,
            "end": end,
            "kernel": row[col(header, "kernel")],
            "bytes_nominal": fnum(row[col(header, "bytes_nominal")]),
            "rate_nominal": fnum(row[col(header, "bytes_per_s_nominal")]),
            "bytes_wa": fnum(row[col(header, "bytes_wa")]),
            "rate_wa": fnum(row[col(header, "bytes_per_s_wa")]),
        })
    return out


def read_meta(path):
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path) as handle:
        for line in handle:
            if "=" in line:
                key, val = line.strip().split("=", 1)
                meta[key] = val
    return meta


def decide_transfers(run_dirs, inspection_hz):
    """Re-derive the clock-versus-data-rate choice from the raw files."""
    hz_values = []
    tegra_mhz = []
    for run in run_dirs:
        for _ts, hz, _mc in read_emc(os.path.join(run, "emc.csv")):
            hz_values.append(hz)
        for _ts, _util, freq in read_tegrastats(os.path.join(run, "tegrastats.csv")):
            if freq:
                tegra_mhz.append(float(freq))
    if inspection_hz is not None:
        hz_values.append(inspection_hz)
    if not hz_values and not tegra_mhz:
        raise SystemExit("no memory-controller frequency in the raw files")
    distinct_hz = sorted(set(hz_values))
    lines = []
    if len(distinct_hz) > 1:
        lines.append("EMC lock was not constant across the raw files: %s" % distinct_hz)
    source_hz = distinct_hz[0] if len(distinct_hz) == 1 else (
        float(np.median(hz_values)) if hz_values else tegra_mhz[0] * 1e6
    )
    if tegra_mhz:
        kind, transfers = classify_hz(float(np.median(tegra_mhz)) * 1e6)
        lines.append(
            "tegrastats frequency median %.3f MHz classified as %s, TRANSFERS_PER_CLOCK=%d"
            % (float(np.median(tegra_mhz)), kind, transfers)
        )
        source = "tegrastats"
    else:
        kind, transfers = classify_hz(source_hz)
        lines.append(
            "tegrastats rows have no frequency field; lock value %.3f MHz classified as %s, TRANSFERS_PER_CLOCK=%d"
            % (source_hz / 1e6, kind, transfers)
        )
        source = "emc lock file"
    if kind == "clock":
        lines.append("the frequency looks like a clock (about 3200), not a data rate (about 6400)")
    else:
        lines.append("the frequency looks like a data rate (about 6400), not a clock (about 3200)")
        lines.append(
            "the named clock constant TRANSFERS_PER_CLOCK stays %d; the value applied to the recorded frequency is 1"
            % TRANSFERS_PER_CLOCK
        )
    return kind, transfers, source, lines, distinct_hz


def window_bandwidth(emc_rows, tegra_rows, windows, transfers):
    """Mean memory-controller byte rate inside the windows, and the source used."""
    if not windows:
        return float("nan"), "none", 0
    tegra_utils = []
    for ts, util, freq in tegra_rows:
        if not freq or not util:
            continue
        if any(start <= ts <= end for start, end in windows):
            tegra_utils.append(fnum(util) / 100.0)
    rates = []
    source = "activity_over_clock_khz"
    if tegra_utils and np.isfinite(tegra_utils).any():
        source = "tegrastats"
        util = float(np.nanmean(tegra_utils))
        hz_list = [hz for ts, hz, _mc in emc_rows if any(start <= ts <= end for start, end in windows)]
        if not hz_list:
            return float("nan"), source, 0
        for hz in hz_list:
            rates.append(bandwidth_bytes_per_s(util, hz, transfers))
    else:
        for ts, hz, mc in emc_rows:
            if mc == "":
                continue
            if any(start <= ts <= end for start, end in windows):
                util = utilization_fraction_from_mc_all(float(mc), hz)
                rates.append(bandwidth_bytes_per_s(util, hz, transfers))
    if not rates:
        return float("nan"), source, 0
    return float(np.mean(rates)), source, len(rates)


# Steady-state rule from the measurement plan: drop the first 2 seconds of a
# condition, then keep a window of at least 10 seconds. Do not form power
# from an iteration shorter than 3 sensor conversions; the window below is
# the energy interval instead.
DROP_SECONDS = 2.0
STEADY_SECONDS = 10.0
MIN_CONVERSIONS = 3
# The campaign goal, not a measured result.
GOAL_BYTE_PER_S = 100e9


def conversion_period_s(path):
    periods = []
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            token = "est_conversion_s="
            if token in line:
                try:
                    periods.append(float(line.split(token, 1)[1].split()[0]))
                except ValueError:
                    pass
    if not periods:
        return None
    return max(periods)


def steady_bounds(start_ns, end_ns, period_s):
    """Return (start, end) of the kept window, or None if it is too short."""
    minimum = STEADY_SECONDS
    if period_s is not None:
        minimum = max(minimum, MIN_CONVERSIONS * period_s)
    begin = start_ns + int(DROP_SECONDS * 1e9)
    if end_ns - begin < int(minimum * 1e9):
        return None
    return begin, end_ns


def overlap_bytes(kernels, w0, w1, key):
    total = 0.0
    for kernel in kernels:
        left = max(kernel["start"], w0)
        right = min(kernel["end"], w1)
        if right <= left:
            continue
        total += kernel[key] * (right - left) / (kernel["end"] - kernel["start"])
    return total


def kernel_span(kernels):
    if not kernels:
        return None
    return min(k["start"] for k in kernels), max(k["end"] for k in kernels)


def load_role_kernels(run, role):
    paths = []
    if role == "victim":
        paths.append(os.path.join(run, "victim.csv"))
    else:
        paths.extend(sorted(glob.glob(os.path.join(run, "contender*.csv"))))
    rows = []
    for path in paths:
        rows.extend(read_kernels(path))
    return [row for row in rows if row["bytes_nominal"] > 0 and row["end"] > row["start"]]


def configuration_of(meta):
    condition = meta.get("condition", "")
    kind = meta.get("contender_kind", "")
    if not kind:
        if condition in ("both", "contender"):
            kind = "cpu"
        elif condition == "compute_control":
            kind = "compute"
        else:
            kind = "none"
    cores_text = meta.get("contender_cores", "")
    if cores_text == "":
        cores = 1 if kind in ("cpu", "compute") else 0
    else:
        cores = int(float(cores_text))
    gpu = int(meta.get("gpu", "1" if kind in ("gpu", "cpu_gpu") else "0"))
    intensity = meta.get("intensity_percent", "na")
    if intensity in ("", "na"):
        intensity_value = None
    else:
        intensity_value = int(float(intensity))
    if kind == "cpu" and intensity_value is None:
        intensity_value = 100
    return condition, kind, cores, gpu, intensity_value


def label_of(kind, cores, gpu, intensity, condition):
    if condition == "idle":
        return "idle"
    if condition == "victim":
        return "victim alone"
    if kind == "compute":
        return "compute bound"
    parts = []
    core_word = "%d core%s" % (cores, "" if cores == 1 else "s") if cores else ""
    if cores and gpu:
        parts.append(core_word + " plus graphics processor")
    elif cores:
        parts.append(core_word)
    elif gpu:
        parts.append("graphics processor")
    if intensity is not None:
        parts.append("at %d percent" % intensity)
    return " ".join(parts) if parts else condition


def analyze_run(run, transfers):
    meta = read_meta(os.path.join(run, "meta.txt"))
    condition, kind, cores, gpu, intensity = configuration_of(meta)
    power_name, pt, pv = read_power(os.path.join(run, "power.csv"))
    period = conversion_period_s(os.path.join(run, "power.csv"))
    emc_rows = read_emc(os.path.join(run, "emc.csv"))
    tegra_rows = read_tegrastats(os.path.join(run, "tegrastats.csv"))
    victim_kernels = load_role_kernels(run, "victim") if condition in ("victim", "both", "compute_control") else []
    contender_kernels = load_role_kernels(run, "contender")
    if victim_kernels:
        span = kernel_span(victim_kernels)
        subject = "victim"
    elif contender_kernels:
        span = kernel_span(contender_kernels)
        subject = "contender"
    elif len(pt):
        span = (int(pt[0]), int(pt[-1]))
        subject = "none"
    else:
        span = None
        subject = "none"
    window = steady_bounds(span[0], span[1], period) if span else None
    result = {
        "run": run,
        "condition": condition,
        "kind": kind,
        "cores": cores,
        "gpu": gpu,
        "intensity": intensity,
        "label": label_of(kind, cores, gpu, intensity, condition),
        "repetition": meta.get("repetition", ""),
        "subject": subject,
        "period_s": period,
        "window_ok": window is not None,
        "power_W": float("nan"),
        "system_bandwidth": float("nan"),
        "victim_bandwidth": float("nan"),
        "victim_bytes": float("nan"),
        "duration_s": float("nan"),
        "system_source": "",
        "power_column": power_name or "",
    }
    if window is None:
        return result
    w0, w1 = window
    duration = (w1 - w0) / 1e9
    _ts, power_sel = samples_in(pt, pv, [(w0, w1)])
    power_sel = power_sel[np.isfinite(power_sel)]
    sys_bw, sys_src, _n = window_bandwidth(emc_rows, tegra_rows, [(w0, w1)], transfers)
    victim_bytes = overlap_bytes(victim_kernels, w0, w1, "bytes_nominal") if victim_kernels else 0.0
    result.update({
        "power_W": float(np.mean(power_sel)) if power_sel.size else float("nan"),
        "system_bandwidth": sys_bw,
        "system_source": sys_src,
        "victim_bandwidth": victim_bytes / duration if victim_kernels else float("nan"),
        "victim_bytes": victim_bytes if victim_kernels else float("nan"),
        "duration_s": duration,
    })
    return result


def with_energy(result, idle_power):
    power = result["power_W"]
    bandwidth = result["system_bandwidth"]
    duration = result["duration_s"]
    victim_bytes = result["victim_bytes"]
    out = dict(result)
    if not (math.isfinite(power) and math.isfinite(bandwidth) and bandwidth > 0 and math.isfinite(duration)):
        out["system_energy_per_byte"] = float("nan")
        out["victim_attributed_energy_per_byte"] = float("nan")
        out["naive_energy_per_byte"] = float("nan")
        return out
    if result["condition"] == "idle":
        out["system_energy_per_byte"] = float("nan")
        out["victim_attributed_energy_per_byte"] = float("nan")
        out["naive_energy_per_byte"] = float("nan")
        return out
    above = power - idle_power
    system = above / bandwidth
    out["system_energy_per_byte"] = system
    if math.isfinite(victim_bytes) and victim_bytes > 0:
        controller_bytes = bandwidth * duration
        share = victim_bytes / controller_bytes if controller_bytes > 0 else float("nan")
        victim_energy = share * above * duration
        out["victim_attributed_energy_per_byte"] = victim_energy / victim_bytes
        out["naive_energy_per_byte"] = above * duration / victim_bytes
    else:
        out["victim_attributed_energy_per_byte"] = float("nan")
        out["naive_energy_per_byte"] = float("nan")
    return out


def fmt(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    return "%.8g" % value


def write_csv(path, header, rows):
    with open(path, "w") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(row) + "\n")


def yerr_from_ci(mean, lo, hi):
    low = []
    high = []
    for m, a, b in zip(mean, lo, hi):
        low.append(0.0 if not (math.isfinite(m) and math.isfinite(a)) else m - a)
        high.append(0.0 if not (math.isfinite(m) and math.isfinite(b)) else b - m)
    return [low, high]


def place_labels(ax, points, xs, ys):
    xmin = min(xs)
    xmax = max(xs)
    span = xmax - xmin if xmax > xmin else 1.0
    order = sorted(range(len(xs)), key=lambda i: (xs[i], ys[i]))
    for rank, i in enumerate(order):
        on_right = (xs[i] - xmin) / span > 0.72
        ax.annotate(
            points[i]["label"],
            (xs[i], ys[i]),
            textcoords="offset points",
            xytext=(-8 if on_right else 8, 18 - (rank % 5) * 16),
            fontsize=7,
            ha="right" if on_right else "left",
            clip_on=False,
        )


def plot_figures(path1, path2, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [p["system_bandwidth"][0] for p in points]
    xlo = [p["system_bandwidth"][1] for p in points]
    xhi = [p["system_bandwidth"][2] for p in points]
    slow = [p["slowdown"][0] for p in points]
    slo = [p["slowdown"][1] for p in points]
    shi = [p["slowdown"][2] for p in points]
    energy = [p["system_energy_per_byte"][0] for p in points]
    elo = [p["system_energy_per_byte"][1] for p in points]
    ehi = [p["system_energy_per_byte"][2] for p in points]
    attributed = [p["victim_attributed_energy_per_byte"][0] for p in points]
    alo = [p["victim_attributed_energy_per_byte"][1] for p in points]
    ahi = [p["victim_attributed_energy_per_byte"][2] for p in points]
    naive = [p["naive_energy_per_byte"][0] for p in points]
    nlo = [p["naive_energy_per_byte"][1] for p in points]
    nhi = [p["naive_energy_per_byte"][2] for p in points]

    fig, ax_slow = plt.subplots(figsize=(10.2, 6.2))
    ax_energy = ax_slow.twinx()
    ax_slow.errorbar(
        xs, slow, xerr=yerr_from_ci(xs, xlo, xhi), yerr=yerr_from_ci(slow, slo, shi),
        fmt="o", color="C2", label="victim bandwidth divided by victim alone bandwidth")
    ax_energy.errorbar(
        xs, energy, yerr=yerr_from_ci(energy, elo, ehi),
        fmt="s", color="C0", label="system energy per byte")
    show_goal = max(x for x in xs if math.isfinite(x)) >= 0.4 * GOAL_BYTE_PER_S
    if show_goal:
        ax_slow.axvline(GOAL_BYTE_PER_S, color="0.4", linestyle="--", label="100 gigabyte per second goal")
    ax_slow.set_xlabel("memory controller bandwidth (byte per second)")
    ax_slow.set_ylabel("victim bandwidth divided by victim alone bandwidth")
    ax_energy.set_ylabel("system energy per byte (joule per byte)")
    ax_slow.set_title("Victim slowdown and system energy per byte")
    left_h, left_l = ax_slow.get_legend_handles_labels()
    right_h, right_l = ax_energy.get_legend_handles_labels()
    place_labels(ax_slow, points, xs, slow)
    ax_slow.legend(left_h + right_h, left_l + right_l, loc="best", fontsize=8)
    fig.text(0.01, 0.01, "Error bars are the 95 percent confidence interval. Each point is one configuration.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path1, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    ax.errorbar(
        xs, attributed, xerr=yerr_from_ci(xs, xlo, xhi), yerr=yerr_from_ci(attributed, alo, ahi),
        fmt="o", color="C0", label="victim-attributed energy per byte")
    ax.errorbar(
        xs, naive, yerr=yerr_from_ci(naive, nlo, nhi),
        fmt="s", color="C3", label="naive energy per byte")
    if show_goal:
        ax.axvline(GOAL_BYTE_PER_S, color="0.4", linestyle="--", label="100 gigabyte per second goal")
    ax.set_xlabel("memory controller bandwidth (byte per second)")
    ax.set_ylabel("energy per byte (joule per byte)")
    ax.set_title("Victim-attributed and naive energy per byte")
    place_labels(ax, points, xs, naive)
    ax.legend(loc="best", fontsize=8)
    fig.text(0.01, 0.01, "Error bars are the 95 percent confidence interval. Naive divides all rail energy by the victim bytes.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path2, dpi=140)
    plt.close(fig)


def difference_ci(left, right):
    """Mean(right) minus mean(left), with a Welch confidence interval."""
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    diff = float(np.mean(b) - np.mean(a))
    if a.size < 2 or b.size < 2 or stats is None:
        return diff, float("nan"), float("nan"), float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se2 = va / a.size + vb / b.size
    if se2 <= 0:
        return diff, diff, diff, float("inf")
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / a.size) ** 2 / (a.size - 1) + (vb / b.size) ** 2 / (b.size - 1))
    half = float(stats.t.ppf(0.975, df) * se)
    return diff, diff - half, diff + half, float(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.campaign, "analysis")
    os.makedirs(out, exist_ok=True)
    peak = assert_peak_formula()

    run_dirs = sorted(glob.glob(os.path.join(args.campaign, "runs", "*")))
    if not run_dirs:
        raise SystemExit("no runs under %s" % args.campaign)
    inspection_hz = None
    decision = os.path.join(args.campaign, "emc_decision.txt")
    if os.path.exists(decision):
        for line in open(decision):
            if line.startswith("emc_lock_hz="):
                inspection_hz = int(line.split("=", 1)[1].strip())
    kind, transfers, source, decision_lines, distinct_hz = decide_transfers(run_dirs, inspection_hz)

    raw = []
    excluded = []
    for run in run_dirs:
        if os.path.exists(os.path.join(run, "EMC_LOCK_FAILED.txt")):
            excluded.append((os.path.basename(run), "memory controller frequency changed"))
            continue
        meta = read_meta(os.path.join(run, "meta.txt"))
        if meta.get("capture_ok", "1") != "1":
            excluded.append((os.path.basename(run), "capture failed"))
            continue
        row = analyze_run(run, transfers)
        if not row["window_ok"]:
            excluded.append((os.path.basename(run), "steady window shorter than 10 seconds or 3 conversions"))
            continue
        raw.append(row)

    idle_powers = [row["power_W"] for row in raw if row["condition"] == "idle" and math.isfinite(row["power_W"])]
    if not idle_powers:
        raise SystemExit("no idle steady windows with VDDQ power")
    idle_power, idle_lo, idle_hi, idle_n = mean_ci(idle_powers)
    results = [with_energy(row, idle_power) for row in raw]

    victim_alone = [row for row in results if row["condition"] == "victim" and math.isfinite(row["victim_bandwidth"])]
    alone_mean = float(np.mean([row["victim_bandwidth"] for row in victim_alone])) if victim_alone else float("nan")
    for row in results:
        if row["subject"] == "victim" and math.isfinite(row["victim_bandwidth"]) and math.isfinite(alone_mean) and alone_mean > 0:
            row["slowdown"] = row["victim_bandwidth"] / alone_mean
        else:
            row["slowdown"] = float("nan")

    run_rows = []
    for row in results:
        run_rows.append([
            os.path.basename(row["run"]),
            row["condition"],
            row["kind"],
            str(row["cores"]),
            str(row["gpu"]),
            "" if row["intensity"] is None else str(row["intensity"]),
            str(row["repetition"]),
            row["label"],
            fmt(row["duration_s"]),
            fmt(row["power_W"]),
            fmt(row["system_bandwidth"]),
            row["system_source"],
            fmt(row["victim_bandwidth"]),
            fmt(row["slowdown"]),
            fmt(row["system_energy_per_byte"]),
            fmt(row["victim_attributed_energy_per_byte"]),
            fmt(row["naive_energy_per_byte"]),
        ])
    write_csv(
        os.path.join(out, "per_run.csv"),
        ["run", "condition", "contender_kind", "contender_cores", "gpu", "intensity_percent",
         "repetition", "label", "steady_window_s", "vddq_power_W", "memory_controller_bandwidth",
         "memory_controller_source", "victim_bandwidth", "victim_slowdown",
         "system_energy_per_byte", "victim_attributed_energy_per_byte", "naive_energy_per_byte"],
        run_rows,
    )

    groups = {}
    for row in results:
        key = (row["condition"], row["kind"], row["cores"], row["gpu"], row["intensity"])
        groups.setdefault(key, []).append(row)

    def group_ci(members, key):
        return mean_ci([member[key] for member in members])

    summary = []
    summary_header = [
        "condition", "contender_kind", "contender_cores", "gpu", "intensity_percent", "label", "repetitions",
        "memory_controller_bandwidth_mean", "memory_controller_bandwidth_ci95_low", "memory_controller_bandwidth_ci95_high",
        "victim_bandwidth_mean", "victim_bandwidth_ci95_low", "victim_bandwidth_ci95_high",
        "victim_slowdown_mean", "victim_slowdown_ci95_low", "victim_slowdown_ci95_high",
        "vddq_power_W_mean", "vddq_power_W_ci95_low", "vddq_power_W_ci95_high",
        "system_energy_per_byte_mean", "system_energy_per_byte_ci95_low", "system_energy_per_byte_ci95_high",
        "victim_attributed_energy_per_byte_mean", "victim_attributed_energy_per_byte_ci95_low",
        "victim_attributed_energy_per_byte_ci95_high",
        "naive_energy_per_byte_mean", "naive_energy_per_byte_ci95_low", "naive_energy_per_byte_ci95_high",
    ]
    ordered = sorted(groups, key=lambda item: (
        item[0], item[1], item[2], item[3], -1 if item[4] is None else item[4]))
    summarized = {}
    for key in ordered:
        members = groups[key]
        summarized[key] = {
            "label": members[0]["label"],
            "system_bandwidth": group_ci(members, "system_bandwidth"),
            "victim_bandwidth": group_ci(members, "victim_bandwidth"),
            "slowdown": group_ci(members, "slowdown"),
            "power": group_ci(members, "power_W"),
            "system_energy_per_byte": group_ci(members, "system_energy_per_byte"),
            "victim_attributed_energy_per_byte": group_ci(members, "victim_attributed_energy_per_byte"),
            "naive_energy_per_byte": group_ci(members, "naive_energy_per_byte"),
            "n": len(members),
        }
        stat = summarized[key]
        condition, ckind, cores, gpu, intensity = key
        summary.append([
            condition, ckind, str(cores), str(gpu),
            "" if intensity is None else str(intensity),
            stat["label"], str(stat["n"]),
            fmt(stat["system_bandwidth"][0]), fmt(stat["system_bandwidth"][1]), fmt(stat["system_bandwidth"][2]),
            fmt(stat["victim_bandwidth"][0]), fmt(stat["victim_bandwidth"][1]), fmt(stat["victim_bandwidth"][2]),
            fmt(stat["slowdown"][0]), fmt(stat["slowdown"][1]), fmt(stat["slowdown"][2]),
            fmt(stat["power"][0]), fmt(stat["power"][1]), fmt(stat["power"][2]),
            fmt(stat["system_energy_per_byte"][0]), fmt(stat["system_energy_per_byte"][1]), fmt(stat["system_energy_per_byte"][2]),
            fmt(stat["victim_attributed_energy_per_byte"][0]), fmt(stat["victim_attributed_energy_per_byte"][1]),
            fmt(stat["victim_attributed_energy_per_byte"][2]),
            fmt(stat["naive_energy_per_byte"][0]), fmt(stat["naive_energy_per_byte"][1]), fmt(stat["naive_energy_per_byte"][2]),
        ])
    write_csv(os.path.join(out, "summary.csv"), summary_header, summary)

    figure_points = []
    for key in ordered:
        condition = key[0]
        if condition not in ("victim", "both", "compute_control"):
            continue
        stat = summarized[key]
        if not math.isfinite(stat["system_bandwidth"][0]):
            continue
        figure_points.append(stat)
    if figure_points:
        plot_figures(
            os.path.join(out, "figure1_slowdown_energy.png"),
            os.path.join(out, "figure2_attributed_vs_naive.png"),
            figure_points,
        )

    # Traffic additivity: both / (victim alone + contender alone), matched on the contender description.
    victim_key = ("victim", "none", 0, 0, None)
    # v1 victim rows may have been inferred as kind none, cores 0.
    victim_stat = None
    for key, stat in summarized.items():
        if key[0] == "victim":
            victim_stat = stat
            victim_key = key
            break
    add_rows = []
    for key, stat in summarized.items():
        if key[0] != "both":
            continue
        alone_key = ("contender",) + key[1:]
        alone = summarized.get(alone_key)
        if alone is None or victim_stat is None:
            continue
        both_bw = stat["system_bandwidth"][0]
        victim_bw = victim_stat["system_bandwidth"][0]
        alone_bw = alone["system_bandwidth"][0]
        total = victim_bw + alone_bw if math.isfinite(victim_bw) and math.isfinite(alone_bw) else float("nan")
        ratio = both_bw / total if math.isfinite(both_bw) and math.isfinite(total) and total != 0 else float("nan")
        add_rows.append([
            stat["label"],
            "" if key[4] is None else str(key[4]),
            str(key[2]), str(key[3]),
            fmt(victim_bw), fmt(alone_bw), fmt(both_bw), fmt(total), fmt(ratio),
        ])
    # Compute-bound control uses condition compute_control, and its alone run is contender/compute.
    for key, stat in summarized.items():
        if key[0] != "compute_control":
            continue
        alone_key = ("contender",) + key[1:]
        alone = summarized.get(alone_key)
        if alone is None or victim_stat is None:
            continue
        both_bw = stat["system_bandwidth"][0]
        victim_bw = victim_stat["system_bandwidth"][0]
        alone_bw = alone["system_bandwidth"][0]
        total = victim_bw + alone_bw if math.isfinite(victim_bw) and math.isfinite(alone_bw) else float("nan")
        ratio = both_bw / total if math.isfinite(both_bw) and math.isfinite(total) and total != 0 else float("nan")
        add_rows.append([
            stat["label"],
            "" if key[4] is None else str(key[4]),
            str(key[2]), str(key[3]),
            fmt(victim_bw), fmt(alone_bw), fmt(both_bw), fmt(total), fmt(ratio),
        ])
    write_csv(
        os.path.join(out, "additivity.csv"),
        ["label", "intensity_percent", "contender_cores", "gpu",
         "memory_controller_bandwidth_victim_alone", "memory_controller_bandwidth_contender_alone",
         "memory_controller_bandwidth_both", "sum_of_alone", "both_over_sum_of_alone"],
        add_rows,
    )

    control_lines = []
    victim_rows = groups.get(victim_key, [])
    control_key = None
    for key in groups:
        if key[0] == "compute_control":
            control_key = key
            break
    control_rows = groups.get(control_key, []) if control_key else []
    for title, field in (
        ("system energy per byte", "system_energy_per_byte"),
        ("victim-attributed energy per byte", "victim_attributed_energy_per_byte"),
        ("naive energy per byte", "naive_energy_per_byte"),
        ("victim slowdown", "slowdown"),
    ):
        diff, lo, hi, df = difference_ci(
            [row[field] for row in victim_rows],
            [row[field] for row in control_rows],
        )
        control_lines.append(
            "%s, compute-bound contender minus victim alone: %s (95 percent confidence interval %s to %s, welch degrees of freedom %s)"
            % (title, fmt(diff), fmt(lo), fmt(hi), fmt(df))
        )

    bandwidths = []
    for key, stat in summarized.items():
        bandwidths.append((stat["system_bandwidth"][0], stat["label"], key[0]))
    finite_bw = [(bw, label, cond) for bw, label, cond in bandwidths if math.isfinite(bw)]
    max_bw, max_label, max_cond = max(finite_bw, key=lambda item: item[0]) if finite_bw else (float("nan"), "", "")

    report = os.path.join(out, "report.txt")
    with open(report, "w") as handle:
        handle.write("Peak formula check: 100 percent utilization at 3200 MHz gives %.6f byte/s.\n" % peak)
        handle.write("Transfers applied to the recorded frequency: %d (%s, source: %s).\n" % (transfers, kind, source))
        for line in decision_lines:
            handle.write(line + "\n")
        if len(distinct_hz) > 1:
            handle.write("Distinct lock values in hertz: %s\n" % distinct_hz)
        handle.write(
            "Idle VDDQ power %.8f W (95 percent confidence interval %s to %s, n=%d), "
            "from steady windows after dropping the first %.0f seconds.\n"
            % (idle_power, fmt(idle_lo), fmt(idle_hi), idle_n, DROP_SECONDS)
        )
        handle.write(
            "Energy uses that steady window, which is at least %.0f seconds and at least %d sensor conversions. "
            "Per-iteration power is not used.\n" % (STEADY_SECONDS, MIN_CONVERSIONS)
        )
        handle.write("System energy per byte = (VDDQ power - idle power) / memory controller bandwidth.\n")
        handle.write(
            "Victim-attributed energy gives the victim a share of rail energy equal to victim bytes divided by "
            "memory controller bytes over the same window. Per victim byte that equals the system energy per byte.\n"
        )
        handle.write("Naive energy per byte divides the whole rail energy by the victim bytes only.\n")
        handle.write("Victim slowdown = victim bandwidth / mean victim-alone bandwidth.\n")
        handle.write("\nMaximum memory controller bandwidth: %s byte/s (%s, %s).\n" % (
            fmt(max_bw), max_label, max_cond))
        if math.isfinite(max_bw) and max_bw >= GOAL_BYTE_PER_S:
            handle.write("The 100 gigabyte per second goal was reached.\n")
        elif math.isfinite(max_bw):
            handle.write("The 100 gigabyte per second goal was not reached.\n")
        handle.write("\nCompute-bound control, difference from victim alone:\n")
        for line in control_lines:
            handle.write(line + "\n")
        if excluded:
            handle.write("\nExcluded runs: %d\n" % len(excluded))
            for name, why in excluded[:20]:
                handle.write("  %s: %s\n" % (name, why))
        handle.write("\nsummary.csv, additivity.csv, figure1_slowdown_energy.png, figure2_attributed_vs_naive.png\n")
    print(open(report).read())
    print("wrote %s" % out)


if __name__ == "__main__":
    main()

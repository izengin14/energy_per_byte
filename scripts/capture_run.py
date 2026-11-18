#!/usr/bin/env python3
"""Record power, tegrastats, perf, and the memory-controller lock together.

Every timestamp is CLOCK_MONOTONIC via time.monotonic_ns(), the same clock
the benchmark CSV rows use.

perf stat is started only for events that `perf list` actually advertises.
A missing binary, a missing event, or a permission error is logged and the
run continues. The events that were used are written to perf_events.txt.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emc_bandwidth import EMC_LOCK_PATH, MC_ALL_PATH

HERE = os.path.dirname(os.path.abspath(__file__))
HWMON = os.path.join(HERE, "capture_hwmon.py")
EMC_RE = re.compile(r"EMC_FREQ\s+(\d+(?:\.\d+)?)%(?:@(\d+(?:\.\d+)?))?")


def read_temps():
    rows = []
    for zone in sorted(glob_zones()):
        try:
            kind = open(os.path.join(zone, "type")).read().strip()
            raw = open(os.path.join(zone, "temp")).read().strip()
        except OSError:
            continue
        rows.append((kind, raw))
    return rows


def glob_zones():
    import glob
    return glob.glob("/sys/class/thermal/thermal_zone*")


def find_perf():
    found = shutil.which("perf")
    if found:
        return found
    import glob
    cands = sorted(glob.glob("/usr/lib/linux-tools/*/perf"))
    for cand in cands:
        if os.access(cand, os.X_OK):
            return cand
    return None


def select_perf_events(perf):
    """Return (events, note). events is a subset of bus_access, mem_access."""
    wanted = ["bus_access", "mem_access"]
    if not perf:
        return [], "perf binary not found; no perf events recorded"
    try:
        proc = subprocess.run(
            [perf, "list"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=60)
        text = proc.stdout or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], "perf list failed: %s" % exc
    chosen = []
    missing = []
    for name in wanted:
        if re.search(r"(?m)(?:^|\s)%s(?:\s|,|$)" % name, text):
            chosen.append(name)
        else:
            missing.append(name)
    note = "perf=%s exit=%s used=%s unavailable=%s" % (
        perf, proc.returncode, ",".join(chosen) or "none", ",".join(missing) or "none")
    return chosen, note


def stop_process(proc, sig=signal.SIGTERM):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
    except OSError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def _read_int_file(path):
    with open(path) as handle:
        return int(handle.read().strip())


def _command_groups(spec):
    """One command, or a list of commands. A command is a list of strings."""
    if not spec:
        return []
    if isinstance(spec[0], (list, tuple)):
        return [list(item) for item in spec]
    return [list(spec)]


def run(outdir, victim=None, contender=None, idle_seconds=None,
        capture_cores=(8, 9, 10, 11), tegrastats_interval_ms=1,
        env_extra=None, victim_log=None, contender_log=None):
    """Run collectors and optional benchmark commands. Return a result dict.

    victim and contender are argv lists. They are responsible for their
    own CPU affinity (taskset or --cpu). This process, tegrastats, and the
    power sampler stay on capture_cores.
    """
    os.makedirs(outdir, exist_ok=True)
    os.sched_setaffinity(0, set(capture_cores))
    stop = threading.Event()
    emc_values = []
    emc_lock = threading.Lock()
    failure = {"emc": None}

    emc_path = os.path.join(outdir, "emc.csv")
    tegra_path = os.path.join(outdir, "tegrastats.csv")
    tegra_raw_path = os.path.join(outdir, "tegrastats_raw.txt")
    power_path = os.path.join(outdir, "power.csv")
    perf_path = os.path.join(outdir, "perf.csv")
    perf_note_path = os.path.join(outdir, "perf_events.txt")
    temp_path = os.path.join(outdir, "temperatures.csv")
    stop_file = os.path.join(outdir, "power.stop")
    if os.path.exists(stop_file):
        os.remove(stop_file)

    try:
        first_hz = _read_int_file(EMC_LOCK_PATH)
    except OSError as exc:
        raise SystemExit("cannot read EMC lock %s: %s" % (EMC_LOCK_PATH, exc))

    def emc_loop():
        with open(emc_path, "w") as handle:
            handle.write("# lock_path=%s\n" % EMC_LOCK_PATH)
            handle.write("# mc_all_path=%s\n" % MC_ALL_PATH)
            handle.write("mono_ns,emc_hz,mc_all\n")
            while not stop.is_set():
                ts = time.monotonic_ns()
                try:
                    hz = _read_int_file(EMC_LOCK_PATH)
                except OSError as exc:
                    failure["emc"] = "EMC lock read failed: %s" % exc
                    stop.set()
                    break
                mc = ""
                try:
                    mc = str(_read_int_file(MC_ALL_PATH))
                except OSError:
                    mc = ""
                handle.write("%d,%d,%s\n" % (ts, hz, mc))
                handle.flush()
                with emc_lock:
                    emc_values.append(hz)
                    if hz != first_hz and failure["emc"] is None:
                        failure["emc"] = (
                            "EMC frequency changed: started at %d Hz, read %d Hz"
                            % (first_hz, hz)
                        )
                        stop.set()
                        break
                stop.wait(0.05)

    emc_thread = threading.Thread(target=emc_loop, name="emc")
    emc_thread.start()

    power_log = open(os.path.join(outdir, "power_stdout.txt"), "w")
    power_proc = subprocess.Popen(
        [sys.executable, HWMON, "--seconds", "86400", "--out", power_path, "--stop-file", stop_file],
        stdout=power_log, stderr=subprocess.STDOUT, text=True)

    tegra_freq = []
    tegra_proc = subprocess.Popen(
        ["tegrastats", "--interval", str(int(tegrastats_interval_ms))],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def tegra_loop():
        with open(tegra_path, "w") as parsed, open(tegra_raw_path, "w") as raw:
            parsed.write("mono_ns,utilization_percent,frequency_mhz\n")
            for line in tegra_proc.stdout:
                ts = time.monotonic_ns()
                raw.write("%d %s" % (ts, line if line.endswith("\n") else line + "\n"))
                match = EMC_RE.search(line)
                util = ""
                freq = ""
                if match:
                    util = match.group(1)
                    if match.group(2) is not None:
                        freq = match.group(2)
                        with emc_lock:
                            tegra_freq.append(float(freq))
                            if len(set(tegra_freq)) > 1 and failure["emc"] is None:
                                failure["emc"] = (
                                    "tegrastats EMC frequency changed: %s"
                                    % sorted(set(tegra_freq))
                                )
                                stop.set()
                parsed.write("%d,%s,%s\n" % (ts, util, freq))
                if stop.is_set():
                    break
            parsed.flush()
            raw.flush()

    tegra_thread = threading.Thread(target=tegra_loop, name="tegrastats")
    tegra_thread.start()

    with open(temp_path, "w") as handle:
        handle.write("when,sensor,millicelsius\n")
        for kind, raw in read_temps():
            handle.write("start,%s,%s\n" % (kind, raw))

    child_env = os.environ.copy()
    if env_extra:
        child_env.update(env_extra)
    victim_proc = None
    victim_log_f = open(victim_log, "w") if victim_log else None
    contender_cmds = _command_groups(contender)
    contender_procs = []
    contender_logs = []
    for index, cmd in enumerate(contender_cmds):
        if contender_log and len(contender_cmds) > 1:
            root, ext = os.path.splitext(contender_log)
            log_path = "%s_%d%s" % (root, index, ext or ".txt")
        else:
            log_path = contender_log
        log_f = open(log_path, "w") if log_path else None
        contender_logs.append(log_f)
        contender_procs.append(subprocess.Popen(
            cmd, env=child_env, stdout=log_f or None, stderr=subprocess.STDOUT))
    if contender_procs and victim:
        time.sleep(0.5)
    if victim:
        victim_proc = subprocess.Popen(
            victim, env=child_env,
            stdout=victim_log_f or None, stderr=subprocess.STDOUT)

    perf_bin = find_perf()
    events, perf_note = select_perf_events(perf_bin)
    perf_proc = None
    perf_start_ns = None
    target = victim_proc or (contender_procs[0] if contender_procs else None)
    if target is not None and events:
        perf_start_ns = time.monotonic_ns()
        perf_proc = subprocess.Popen(
            [perf_bin, "stat", "-I", "100", "-e", ",".join(events), "-p", str(target.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1)
    elif target is not None and not events:
        perf_note += "; perf stat not started"

    perf_rows = []
    perf_err_text = []

    def perf_loop():
        if perf_proc is None:
            return
        # perf stat -I writes the interval table on stderr.
        for line in perf_proc.stderr:
            perf_err_text.append(line)
            low = line.lower()
            if "not supported" in low or "permission" in low or "access denied" in low:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                rel = float(parts[0])
            except ValueError:
                continue
            value = parts[1].replace(",", "")
            if value.startswith("<"):
                value = "nan"
            event = parts[-1]
            if perf_start_ns is None:
                continue
            ts = perf_start_ns + int(rel * 1e9)
            perf_rows.append((ts, rel, value, event))

    perf_thread = threading.Thread(target=perf_loop, name="perf")
    perf_thread.start()

    try:
        if victim_proc is not None:
            victim_proc.wait()
            for proc in contender_procs:
                stop_process(proc)
        elif contender_procs:
            for proc in contender_procs:
                proc.wait()
        elif idle_seconds is not None:
            time.sleep(float(idle_seconds))
        else:
            raise SystemExit("capture_run needs a victim, a contender, or idle_seconds")
    finally:
        stop_process(victim_proc)
        for proc in contender_procs:
            stop_process(proc)
        open(stop_file, "w").write("stop\n")
        try:
            power_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stop_process(power_proc)
        stop_process(tegra_proc)
        stop.set()
        stop_process(perf_proc)
        emc_thread.join(timeout=5)
        tegra_thread.join(timeout=5)
        perf_thread.join(timeout=5)
        power_log.close()
        if victim_log_f:
            victim_log_f.close()
        for log_f in contender_logs:
            if log_f:
                log_f.close()

    with open(temp_path, "a") as handle:
        for kind, raw in read_temps():
            handle.write("end,%s,%s\n" % (kind, raw))

    with open(perf_path, "w") as handle:
        handle.write("# %s\n" % perf_note)
        if perf_start_ns is not None:
            handle.write("# perf_start_ns=%d\n" % perf_start_ns)
        handle.write("mono_ns,interval_s,value,event\n")
        for row in perf_rows:
            handle.write("%d,%.6f,%s,%s\n" % row)
    denied = any(
        ("permission" in line.lower() or "access denied" in line.lower() or "not supported" in line.lower())
        for line in perf_err_text
    )
    with open(perf_note_path, "w") as handle:
        handle.write(perf_note + "\n")
        if denied:
            handle.write("perf stat reported that an event is unsupported or not permitted\n")
        if not perf_rows and target is not None:
            handle.write("no perf interval rows were parsed\n")
        tail = "".join(perf_err_text)[-2000:]
        if tail:
            handle.write("--- perf stat output ---\n")
            handle.write(tail)
            if not tail.endswith("\n"):
                handle.write("\n")

    distinct = sorted(set(emc_values))
    if failure["emc"]:
        message = failure["emc"]
        with open(os.path.join(outdir, "EMC_LOCK_FAILED.txt"), "w") as handle:
            handle.write(message + "\n")
            handle.write("values_hz=%s\n" % distinct)
        print("EMC LOCK FAILED: " + message, file=sys.stderr)
        return {"ok": False, "emc_hz": distinct, "message": message}
    if len(distinct) != 1:
        message = "EMC frequency was not constant: %s" % distinct
        print("EMC LOCK FAILED: " + message, file=sys.stderr)
        with open(os.path.join(outdir, "EMC_LOCK_FAILED.txt"), "w") as handle:
            handle.write(message + "\n")
        return {"ok": False, "emc_hz": distinct, "message": message}
    tegra_set = sorted(set(tegra_freq))
    if len(tegra_set) > 1:
        message = "tegrastats EMC frequency changed: %s" % tegra_set
        print("EMC LOCK FAILED: " + message, file=sys.stderr)
        with open(os.path.join(outdir, "EMC_LOCK_FAILED.txt"), "w") as handle:
            handle.write(message + "\n")
        return {"ok": False, "emc_hz": distinct, "message": message}
    return {
        "ok": True,
        "emc_hz": distinct,
        "tegrastats_mhz": tegra_set,
        "perf_note": perf_note,
        "perf_rows": len(perf_rows),
    }

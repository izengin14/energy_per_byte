"""Memory-controller bandwidth from clock and utilization.

The bus width and the double-data-rate factor are not measured on this
board. They come from the NVIDIA Jetson AGX Orin technical brief: a
256-bit LPDDR5 interface, peak 204.8 GB/s at 3200 MHz.
"""

BUS_WIDTH_BYTES = 32
# LPDDR5 transfers on both edges of the memory-controller clock.
# Use this when the recorded frequency is that clock (about 3200 MHz).
TRANSFERS_PER_CLOCK = 2

EMC_LOCK_PATH = "/sys/kernel/nvpmodel_emc_cap/emc"
MC_ALL_PATH = "/sys/kernel/actmon_avg_activity/mc_all"

# 100 percent of a 3200 MHz clock must come out of the formula as 204.8 GB/s.
PEAK_BYTES_PER_S = 204.8e9
PEAK_CLOCK_HZ = 3200e6


def bandwidth_bytes_per_s(utilization_fraction, emc_hz, transfers_per_clock):
    return (
        float(utilization_fraction)
        * float(emc_hz)
        * float(transfers_per_clock)
        * BUS_WIDTH_BYTES
    )


def assert_peak_formula():
    """Fail if the named constants do not reproduce the published peak."""
    peak = bandwidth_bytes_per_s(1.0, PEAK_CLOCK_HZ, TRANSFERS_PER_CLOCK)
    if abs(peak - PEAK_BYTES_PER_S) > 1.0:
        raise SystemExit(
            "sanity check failed: 100 percent at 3200 MHz gives %.6f byte/s, "
            "the formula must give 204.8 GB/s" % peak
        )
    return peak


def classify_mhz(mhz):
    """Decide whether a measured frequency number is the clock or the data rate.

    The measurement plan: a value about 3200 is the clock, a value about
    6400 is already the LPDDR5 data rate. The split used here is
    2000-4500 MHz versus 5000-8000 MHz.
    """
    mhz = float(mhz)
    if 2000.0 <= mhz <= 4500.0:
        return "clock", TRANSFERS_PER_CLOCK
    if 5000.0 <= mhz <= 8000.0:
        return "data_rate", 1
    raise SystemExit(
        "EMC frequency %.3f MHz is neither a clock near 3200 nor a data rate near 6400"
        % mhz
    )


def classify_hz(hz):
    return classify_mhz(float(hz) / 1e6)


def utilization_fraction_from_mc_all(mc_all, emc_hz):
    """Activity divided by the memory-controller clock in kHz.

    jtop reads /sys/kernel/actmon_avg_activity/mc_all and divides by the
    EMC rate in kHz (debugfs rate in Hz, divided by 1000). See
    jtop/core/memory.py read_emc, which cites NVIDIA developer forum
    topic 107479: that activity value is what tegrastats turns into the
    percent in EMC_FREQ. tegrastats on this boot opens the same mc_all
    file (the path is in the tegrastats binary) and leaves the percent
    at 0 when it cannot read the clock from debugfs.
    """
    khz = float(emc_hz) / 1000.0
    if khz <= 0:
        return float("nan")
    return float(mc_all) / khz

#!/usr/bin/env python3
"""INA3221 capture for the energy-per-byte runs.

Adapted from the local capture_hwmon.py (idea2_exp/capture_hwmon.py; the
analiz/scripts copy named in the plan is not on this machine).

The driver's curr*_input and in*_input files are mode 0400 on this board.
When they cannot be opened, the script reads the shunt and bus registers
with I2C_SLAVE_FORCE and applies the same conversion as the hwmon driver.
The configuration register is never written.

    shunt counts = sign_extend(raw >> 3, 12)
    current_mA   = round(counts * 40 uV * 1000 / R_uohm)
    bus_mV       = sign_extend(raw >> 3, 12) * 8
    power_W      = bus_mV * current_mA / 1e6

The 40 uV shunt LSB and the 8 mV bus LSB are the INA3221 datasheet values
(SBOS576). The 3-bit shift matches the Linux hwmon ina3221 driver.
"""
import argparse
import fcntl
import glob
import os
import sys
import time

I2C_SLAVE_FORCE = 0x0706
SHUNT_LSB_UV = 40
BUS_LSB_MV = 8
AVG = {0: 1, 1: 4, 2: 16, 3: 64, 4: 128, 5: 256, 6: 512, 7: 1024}
CT_US = {0: 140, 1: 204, 2: 332, 3: 588, 4: 1100, 5: 2116, 6: 4156, 7: 8244}


class I2C:
    def __init__(self, bus=1):
        self.fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
        self.addr = None

    def read_reg(self, addr, reg):
        if self.addr != addr:
            fcntl.ioctl(self.fd, I2C_SLAVE_FORCE, addr)
            self.addr = addr
        os.write(self.fd, bytes([reg]))
        data = os.read(self.fd, 2)
        if len(data) != 2:
            raise OSError("short i2c read")
        return (data[0] << 8) | data[1]

    def close(self):
        os.close(self.fd)


def div_round_closest(num, den):
    if den == 0:
        return None
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def sign_extend_12(raw):
    v = raw >> 3
    if v & 0x1000:
        v -= 0x2000
    return v


def counts_to_mA(raw, r_uohm):
    return div_round_closest(sign_extend_12(raw) * SHUNT_LSB_UV * 1000, r_uohm)


def raw_to_bus_mV(raw):
    return sign_extend_12(raw) * BUS_LSB_MV


def decode_config(cfg):
    nch = bin((cfg >> 12) & 0x7).count("1") or 1
    avg = AVG.get((cfg >> 9) & 0x7, 1)
    vbus = CT_US.get((cfg >> 6) & 0x7, 0)
    vsh = CT_US.get((cfg >> 3) & 0x7, 0)
    period_s = avg * (vbus + vsh) * 1e-6 * nch
    return avg, vbus, vsh, cfg & 0x7, period_s


def ina_nodes():
    out = []
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(h, "name")).read().strip() != "ina3221":
                continue
        except OSError:
            continue
        addr = "?"
        try:
            dev = os.path.basename(os.path.realpath(os.path.join(h, "device")))
            if "-" in dev:
                addr = "0x" + dev.split("-")[1][-2:]
        except OSError:
            pass
        out.append((h, addr))
    return out


def dt_label(addr, idx):
    if idx == 4 or not str(addr).startswith("0x"):
        return None
    node = "/sys/firmware/devicetree/base/i2c@c240000/ina3221@%s/channel@%d/label" % (
        addr[2:], idx - 1)
    try:
        return open(node, "rb").read().split(b"\x00", 1)[0].decode().strip()
    except OSError:
        return None


def dt_shunt(addr, idx):
    if not str(addr).startswith("0x"):
        return None
    node = (
        "/sys/firmware/devicetree/base/i2c@c240000/ina3221@%s/channel@%d/shunt-resistor-micro-ohms"
        % (addr[2:], idx - 1)
    )
    try:
        raw = open(node, "rb").read()
        return int.from_bytes(raw[:4], "big")
    except OSError:
        return None


def clean_label(text):
    if not text:
        return None
    return text.strip().replace(" ", "_").replace(",", "")


class RailSampler:
    """One-shot probe, then repeated samples of current, bus voltage, and power."""

    def __init__(self):
        self.channels = []
        self.meta = []
        self.sysfs_ok = False
        self.i2c = None
        self.cfgs = {}
        self._build()

    def _build(self):
        for h, addr in ina_nodes():
            ui = None
            try:
                ui = open(os.path.join(h, "update_interval")).read().strip()
            except OSError:
                ui = "unreadable"
            self.meta.append("%s update_interval_ms=%s" % (addr, ui))
            for idx in (1, 2, 3, 4):
                curr_path = os.path.join(h, "curr%d_input" % idx)
                if not os.path.exists(curr_path):
                    continue
                lab = None
                try:
                    lab = clean_label(open(os.path.join(h, "curr%d_label" % idx)).read())
                except OSError:
                    lab = clean_label(dt_label(addr, idx))
                if lab is None:
                    lab = clean_label(dt_label(addr, idx))
                r = None
                if idx <= 3:
                    try:
                        r = int(open(os.path.join(h, "shunt%d_resistor" % idx)).read().strip())
                    except OSError:
                        r = dt_shunt(addr, idx)
                addr_i = int(addr, 16) if str(addr).startswith("0x") else None
                name = "%s_ch%d" % (addr, idx) + (("_%s" % lab) if lab else "")
                self.channels.append({
                    "name": name,
                    "label": lab or "",
                    "curr_path": curr_path,
                    "bus_path": os.path.join(h, "in%d_input" % idx),
                    "addr": addr_i,
                    "idx": idx,
                    "r": r,
                    "shunt_reg": {1: 0x01, 2: 0x03, 3: 0x05}.get(idx),
                    "bus_reg": {1: 0x02, 2: 0x04, 3: 0x06}.get(idx),
                })
        if not self.channels:
            raise SystemExit("No ina3221 curr*_input found.")
        self.sysfs_ok = self._probe_sysfs()
        if not self.sysfs_ok:
            self.i2c = I2C(1)
            for c in self.channels:
                if c["addr"] is None or c["addr"] in self.cfgs:
                    continue
                try:
                    self.cfgs[c["addr"]] = self.i2c.read_reg(c["addr"], 0x00)
                except OSError as exc:
                    self.cfgs[c["addr"]] = None
                    print("config read 0x%02x failed: %s" % (c["addr"], exc), file=sys.stderr)

    def _probe_sysfs(self):
        for c in self.channels:
            try:
                open(c["curr_path"]).read()
                return True
            except OSError:
                return False
        return False

    def header_lines(self):
        lines = list(self.meta)
        lines.append("capture_backend=%s config_register_written=no" % (
            "sysfs" if self.sysfs_ok else "i2c_slave_force_readonly"))
        lines.append(
            "current_mA = round(sign_extend(shunt>>3,12) * %d uV * 1000 / shunt_uohm)"
            % SHUNT_LSB_UV
        )
        lines.append(
            "bus_mV = sign_extend(bus>>3,12) * %d ; power_W = bus_mV * current_mA / 1e6"
            % BUS_LSB_MV
        )
        for addr, cfg in sorted(self.cfgs.items()):
            if cfg is None:
                lines.append("0x%02x config=unread" % addr)
                continue
            avg, vbus, vsh, mode, period = decode_config(cfg)
            lines.append(
                "0x%02x config=0x%04x avg=%d vbus_ct_us=%d vsh_ct_us=%d mode=%d est_conversion_s=%.6f"
                % (addr, cfg, avg, vbus, vsh, mode, period)
            )
        for c in self.channels:
            if c["idx"] <= 3:
                lines.append("%s shunt_uohm=%s" % (c["name"], c["r"]))
        return lines

    def column_names(self):
        names = []
        for c in self.channels:
            names.append(c["name"] + "_mA")
            if c["idx"] <= 3:
                names.append(c["name"] + "_bus_mV")
                names.append(c["name"] + "_W")
        return names

    def _i2c_reg(self, addr, reg):
        last = None
        for _ in range(3):
            try:
                return self.i2c.read_reg(addr, reg)
            except OSError as exc:
                last = exc
                self.i2c.addr = None
        raise OSError(last)

    def sample(self):
        """Return (values aligned with column_names(), error_count)."""
        vals = []
        errors = 0
        currents = {}
        if self.sysfs_ok:
            for c in self.channels:
                try:
                    ma = float(open(c["curr_path"]).read().strip())
                except (OSError, ValueError):
                    ma = float("nan")
                    errors += 1
                currents[(c["addr"], c["idx"])] = ma
                vals.append(ma)
                if c["idx"] > 3:
                    continue
                try:
                    mv = float(open(c["bus_path"]).read().strip())
                except (OSError, ValueError):
                    mv = float("nan")
                    errors += 1
                watts = mv * ma / 1e6 if mv == mv and ma == ma else float("nan")
                vals.append(mv)
                vals.append(watts)
            return vals, errors

        raw_ma = {}
        raw_mv = {}
        for c in self.channels:
            if c["idx"] == 4:
                continue
            if c["r"] in (None, 0) or c["shunt_reg"] is None:
                raw_ma[(c["addr"], c["idx"])] = float("nan")
                raw_mv[(c["addr"], c["idx"])] = float("nan")
                errors += 1
                continue
            try:
                sraw = self._i2c_reg(c["addr"], c["shunt_reg"])
                braw = self._i2c_reg(c["addr"], c["bus_reg"])
                ma = counts_to_mA(sraw, c["r"])
                mv = raw_to_bus_mV(braw)
                raw_ma[(c["addr"], c["idx"])] = float(ma)
                raw_mv[(c["addr"], c["idx"])] = float(mv)
            except OSError:
                raw_ma[(c["addr"], c["idx"])] = float("nan")
                raw_mv[(c["addr"], c["idx"])] = float("nan")
                errors += 1
        for c in self.channels:
            if c["idx"] == 4:
                parts = [raw_ma.get((c["addr"], i)) for i in (1, 2, 3)]
                if any(p is None or p != p for p in parts):
                    vals.append(float("nan"))
                    errors += 1
                else:
                    vals.append(float(sum(parts)))
                continue
            ma = raw_ma.get((c["addr"], c["idx"]), float("nan"))
            mv = raw_mv.get((c["addr"], c["idx"]), float("nan"))
            watts = mv * ma / 1e6 if mv == mv and ma == ma else float("nan")
            vals.extend((ma, mv, watts))
        return vals, errors

    def vddq_channel(self):
        for c in self.channels:
            if "VDDQ" in c["name"].upper():
                return c
        return None

    def vddq_reading(self):
        """Watts, bus volts, and shunt micro-ohms for the VDDQ channel."""
        channel = self.vddq_channel()
        if channel is None:
            return None
        vals, _err = self.sample()
        names = self.column_names()
        by_name = dict(zip(names, vals))
        watts = by_name.get(channel["name"] + "_W")
        bus_mv = by_name.get(channel["name"] + "_bus_mV")
        return watts, bus_mv, channel["r"]

    def close(self):
        if self.i2c is not None:
            self.i2c.close()
            self.i2c = None


def _fmt(v):
    if v != v:
        return "nan"
    if isinstance(v, float) and abs(v - round(v)) < 1e-9 and abs(v) < 1e12:
        return str(int(round(v)))
    return "%.8g" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-file", default=None)
    a = ap.parse_args()
    sampler = RailSampler()
    names = sampler.column_names()
    n_err = 0
    n_ok = 0
    with open(a.out, "w") as f:
        for line in sampler.header_lines():
            f.write("# %s\n" % line)
        f.write("# channels: " + ", ".join(names) + "\n")
        f.write("mono_ns," + ",".join(names) + "\n")
        end = time.monotonic() + a.seconds
        next_flush = time.monotonic() + 1.0
        while time.monotonic() < end:
            if a.stop_file and os.path.exists(a.stop_file):
                break
            vals, err = sampler.sample()
            n_err += err
            n_ok += len(vals)
            f.write("%d,%s\n" % (time.monotonic_ns(), ",".join(_fmt(v) for v in vals)))
            now = time.monotonic()
            if now >= next_flush:
                f.flush()
                next_flush = now + 1.0
        f.flush()
    sampler.close()
    print("wrote %s ; channels: %s ; backend=%s read_errors=%d" % (
        a.out, names, "sysfs" if sampler.sysfs_ok else "i2c", n_err))


if __name__ == "__main__":
    main()

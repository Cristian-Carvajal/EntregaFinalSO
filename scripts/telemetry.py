"""Telemetría de GPU (NVML) y CPU (/proc, /sys) muestreada en un proceso separado.

Uso como módulo:
    with Telemetry(run_dir / "matmul_telemetria.csv", interval=0.2):
        ...carga de trabajo...
    resumen = summarize(csv_path, t0, t1)

Uso por línea de comandos (útil durante la demostración):
    python scripts/telemetry.py --out results/demo.csv --interval 0.5

Columnas: frecuencia del reloj de los SM y de la memoria (MHz), temperatura (°C),
potencia (W), estado P, utilización, VRAM usada, motivos de limitación de reloj,
y del lado de la CPU: utilización, frecuencia, temperatura y contador RAPL (µJ).
El muestreo corre en otro proceso para no competir por el GIL con la carga medida.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

FIELDS = [
    "t", "gpu_util", "vram_util", "vram_mib", "sm_mhz", "mem_mhz", "gpu_temp_c",
    "gpu_w", "pstate", "clk_reasons", "cpu_util", "cpu_mhz", "cpu_temp_c", "rapl_uj", "ram_mib",
]


# ---------------------------------------------------------------- CPU
def _rapl_path() -> str | None:
    """Contador de energía del paquete de la CPU (Intel RAPL). Suele requerir root."""
    for p in sorted(glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj")):
        if p.count(":") == 1:  # paquete, no subdominio
            try:
                open(p).read()
                return p
            except OSError:
                return None
    return None


def _cpu_mhz() -> float | None:
    """Frecuencia media actual de los núcleos. En WSL2 no existe cpufreq: se usa /proc/cpuinfo."""
    vals = []
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            vals.append(int(open(p).read()) / 1000)
        except OSError:
            pass
    if not vals:
        try:
            vals = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
        except OSError:
            pass
    return round(sum(vals) / len(vals), 1) if vals else None


def _cpu_temp(psutil) -> float | None:
    try:
        temps = psutil.sensors_temperatures()
    except Exception:  # noqa: BLE001
        return None
    for key in ("coretemp", "k10temp", "zenpower", "acpitz"):
        if key in temps and temps[key]:
            pkg = [t for t in temps[key] if "Package" in (t.label or "") or "Tctl" in (t.label or "")]
            return (pkg or temps[key])[0].current
    for entries in temps.values():
        if entries:
            return entries[0].current
    return None


# ---------------------------------------------------------------- GPU
class _GPU:
    def __init__(self, index: int):
        self.ok = False
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.nv = nv
            self.h = nv.nvmlDeviceGetHandleByIndex(index)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[telemetria] NVML no disponible: {e}", file=sys.stderr)

    def _try(self, fn, *a, default=None):
        try:
            return fn(*a)
        except Exception:  # noqa: BLE001
            return default

    def sample(self) -> dict:
        if not self.ok:
            return {}
        nv, h = self.nv, self.h
        util = self._try(nv.nvmlDeviceGetUtilizationRates, h)
        mem = self._try(nv.nvmlDeviceGetMemoryInfo, h)
        power = self._try(nv.nvmlDeviceGetPowerUsage, h)  # mW
        reasons_fn = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        return {
            "gpu_util": util.gpu if util else None,
            "vram_util": util.memory if util else None,
            "vram_mib": round(mem.used / 2**20) if mem else None,
            "sm_mhz": self._try(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
            "mem_mhz": self._try(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
            "gpu_temp_c": self._try(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
            "gpu_w": round(power / 1000, 2) if power is not None else None,
            "pstate": self._try(nv.nvmlDeviceGetPerformanceState, h),
            "clk_reasons": self._try(reasons_fn, h) if reasons_fn else None,
        }


# ---------------------------------------------------------------- muestreador
def _sampler(path: str, interval: float, stop, ready, gpu_index: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # el padre decide cuándo parar
    import psutil

    gpu = _GPU(gpu_index)
    rapl = _rapl_path()
    psutil.cpu_percent(None)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        ready.set()
        nxt = time.monotonic()
        while not stop.is_set():
            row = {"t": round(time.time(), 3)}
            row.update(gpu.sample())
            row["cpu_util"] = psutil.cpu_percent(None)
            row["cpu_mhz"] = _cpu_mhz()
            row["cpu_temp_c"] = _cpu_temp(psutil)
            if rapl:
                try:
                    row["rapl_uj"] = int(open(rapl).read())
                except OSError:
                    pass
            row["ram_mib"] = round(psutil.virtual_memory().used / 2**20)
            w.writerow(row)
            f.flush()
            nxt += interval
            stop.wait(max(0.0, nxt - time.monotonic()))


class Telemetry:
    def __init__(self, path: Path, interval: float = 0.2, gpu_index: int = 0):
        self.path, self.interval, self.gpu_index = Path(path), interval, gpu_index

    def __enter__(self):
        ctx = mp.get_context("spawn")
        self._stop, ready = ctx.Event(), ctx.Event()
        self._p = ctx.Process(target=_sampler, args=(str(self.path), self.interval, self._stop, ready,
                                                       self.gpu_index), daemon=True)
        self._p.start()
        ready.wait(15)
        time.sleep(2 * self.interval)  # línea base previa a la carga
        return self

    def __exit__(self, *exc):
        time.sleep(2 * self.interval)
        self._stop.set()
        self._p.join(10)
        return False


# ---------------------------------------------------------------- resumen
def load(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
    return rows


def _integrate(rows, key, t0, t1):
    """Integral trapezoidal de rows[key] entre t0 y t1 (unidades·s)."""
    pts = [(r["t"], r[key]) for r in rows if r.get(key) is not None and t0 <= r["t"] <= t1]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:])), len(pts)


def energia_gpu_j(rows, t0, t1):
    """Energía de la GPU entre t0 y t1, con la potencia interpolada en los dos extremos.

    Sirve para ventanas más cortas que dos muestras, que summarize() deja sin dato.
    """
    pts = [(r["t"], r["gpu_w"]) for r in rows if r.get("gpu_w") is not None]
    if len(pts) < 2 or t0 < pts[0][0] or t1 > pts[-1][0]:
        return None

    def w(t):
        i = min(max(bisect.bisect_left(pts, (t,)), 1), len(pts) - 1)
        (ta, wa), (tb, wb) = pts[i - 1], pts[i]
        return wa + (wb - wa) * (t - ta) / (tb - ta)

    v = [(t0, w(t0))] + [p for p in pts if t0 < p[0] < t1] + [(t1, w(t1))]
    return round(sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(v, v[1:])), 2)


def summarize(path: Path, t0: float, t1: float, rows: list[dict] | None = None) -> dict:
    """Resumen de una ventana [t0, t1]: energía, potencia, relojes, ciclos estimados y temperatura."""
    rows = rows if rows is not None else load(path)
    win = [r for r in rows if t0 <= r["t"] <= t1]
    out = {"muestras": len(win), "duracion_s": t1 - t0}
    if not win:
        return out

    def stat(key, fn):
        v = [r[key] for r in win if r.get(key) is not None]
        return round(fn(v), 2) if v else None

    e_gpu, n = _integrate(rows, "gpu_w", t0, t1)
    mhz_s, _ = _integrate(rows, "sm_mhz", t0, t1)
    out.update({
        "gpu_energia_j": round(e_gpu, 2) if n >= 2 else None,
        "gpu_w_media": stat("gpu_w", lambda v: sum(v) / len(v)),
        "gpu_w_max": stat("gpu_w", max),
        "sm_mhz_media": stat("sm_mhz", lambda v: sum(v) / len(v)),
        "sm_mhz_max": stat("sm_mhz", max),
        # ciclos de reloj de los SM ≈ ∫ f(t) dt  (estimación a partir del muestreo)
        "sm_ciclos_est": round(mhz_s * 1e6) if n >= 2 else None,
        "gpu_temp_max": stat("gpu_temp_c", max),
        "gpu_util_media": stat("gpu_util", lambda v: sum(v) / len(v)),
        "vram_mib_max": stat("vram_mib", max),
        "pstate_min": stat("pstate", min),
        "cpu_util_media": stat("cpu_util", lambda v: sum(v) / len(v)),
        "cpu_mhz_media": stat("cpu_mhz", lambda v: sum(v) / len(v)),
        "cpu_temp_max": stat("cpu_temp_c", max),
    })
    rapl = [r["rapl_uj"] for r in win if r.get("rapl_uj") is not None]
    if len(rapl) >= 2:
        d = rapl[-1] - rapl[0]
        if d < 0:  # el contador dio la vuelta
            d += 2**32
        out["cpu_energia_j"] = round(d / 1e6, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--print", action="store_true", help="imprime cada muestra en pantalla")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Telemetry(Path(a.out), a.interval, a.gpu):
        print(f"Registrando en {a.out} cada {a.interval}s. Ctrl+C para terminar.")
        try:
            while True:
                time.sleep(a.interval)
                if a.print:
                    last = open(a.out).read().strip().splitlines()[-1]
                    print(last)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

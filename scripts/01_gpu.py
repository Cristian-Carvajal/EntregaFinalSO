"""Punto 1 de la propuesta · La GPU y sus características, y su consumo en reposo.

Consulta la GPU por dos caminos y guarda <corrida>/gpu.json:
  - NVML (la biblioteca que usa nvidia-smi): nombre, driver, VRAM, relojes máximos,
    límite de potencia, enlace PCIe.
  - CUDA (vía PyTorch): capacidad de cómputo y número de multiprocesadores (SM).

Antes de crear un contexto CUDA, muestrea durante --reposo-s segundos el estado P,
la potencia y el reloj de la GPU sin carga, para comprobar que baja a un estado de
bajo consumo (la propuesta dice P5/P8 con 3-8 W).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from common import host_info, results_dir, write_json


def nvml_handle(index: int):
    import pynvml as nv
    nv.nvmlInit()
    return nv, nv.nvmlDeviceGetHandleByIndex(index)


def _get(fn, *a):
    try:
        v = fn(*a)
        return v.decode() if isinstance(v, bytes) else v
    except Exception:  # noqa: BLE001
        return None


def nvml_info(nv, h) -> dict:
    cuda_drv = _get(nv.nvmlSystemGetCudaDriverVersion)
    mem = _get(nv.nvmlDeviceGetMemoryInfo, h)
    return {
        "nombre": _get(nv.nvmlDeviceGetName, h),
        "driver": _get(nv.nvmlSystemGetDriverVersion),
        "cuda_driver": f"{cuda_drv // 1000}.{cuda_drv % 1000 // 10}" if cuda_drv else None,
        "vram_total_mib": mem.total // 2**20 if mem else None,
        "sm_mhz_max": _get(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM),
        "mem_mhz_max": _get(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_MEM),
        "limite_potencia_w": (_get(nv.nvmlDeviceGetEnforcedPowerLimit, h) or 0) / 1000,
        "pcie_gen_actual": _get(nv.nvmlDeviceGetCurrPcieLinkGeneration, h),
        "pcie_ancho_actual": _get(nv.nvmlDeviceGetCurrPcieLinkWidth, h),
        "pcie_gen_max": _get(nv.nvmlDeviceGetMaxPcieLinkGeneration, h),
    }


def reposo(nv, h, segundos: float, intervalo: float = 0.5) -> dict:
    """Muestras de la GPU sin carga: estado P, potencia (W), reloj SM (MHz), temperatura (°C)."""
    muestras = []
    t_fin = time.time() + segundos
    while time.time() < t_fin:
        p = _get(nv.nvmlDeviceGetPowerUsage, h)
        mem = _get(nv.nvmlDeviceGetMemoryInfo, h)
        muestras.append({"pstate": _get(nv.nvmlDeviceGetPerformanceState, h),
                         "w": p / 1000 if p is not None else None,
                         "sm_mhz": _get(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
                         "temp_c": _get(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
                         "vram_usada_mib": mem.used // 2**20 if mem else None})
        time.sleep(intervalo)

    def med(k):
        v = [m[k] for m in muestras if m[k] is not None]
        return round(statistics.median(v), 2) if v else None

    estados = [m["pstate"] for m in muestras if m["pstate"] is not None]
    return {"segundos": segundos, "muestras": len(muestras),
            "pstate_mas_frecuente": f"P{statistics.mode(estados)}" if estados else None,
            "pstates_vistos": sorted({f"P{e}" for e in estados}),
            "potencia_w_mediana": med("w"), "sm_mhz_mediana": med("sm_mhz"),
            "temp_c_mediana": med("temp_c"), "vram_usada_mib_mediana": med("vram_usada_mib")}


def cuda_info(index: int) -> dict:
    try:
        import torch
    except ImportError as e:
        return {"error": str(e)}
    d = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "disponible": torch.cuda.is_available()}
    if d["disponible"]:
        p = torch.cuda.get_device_properties(index)
        d.update({"capacidad_computo": f"{p.major}.{p.minor}", "multiprocesadores_sm": p.multi_processor_count,
                  "vram_total_mib": p.total_memory // 2**20})
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--reposo-s", type=float, default=10, help="segundos de muestreo sin carga")
    a = ap.parse_args()
    run = results_dir(a.out)
    try:
        nv, h = nvml_handle(a.gpu)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"NVML no disponible (¿driver de NVIDIA instalado?): {e}")
    data = {"equipo": host_info(), "nvml": nvml_info(nv, h)}
    print(f"Midiendo la GPU en reposo durante {a.reposo_s:.0f} s (no abrir programas que la usen)...")
    data["reposo"] = reposo(nv, h, a.reposo_s)   # antes de crear un contexto CUDA, que la despierta
    data["cuda"] = cuda_info(a.gpu)
    write_json(run / "gpu.json", data)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

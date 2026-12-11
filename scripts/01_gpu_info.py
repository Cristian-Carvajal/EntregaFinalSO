"""E1 · Características de la GPU vistas desde el espacio de usuario.

Consulta la GPU por dos caminos y guarda <run>/gpu_info.json:
  - CUDA (vía PyTorch): nombre, VRAM total, capacidad de cómputo, número de SM.
  - NVML (la biblioteca de nvidia-smi): driver, versión CUDA del driver, estado P,
    relojes máximos, límite de potencia, enlace PCIe.
"""
from __future__ import annotations

import argparse
import json

from common import host_info, results_dir, write_json


def nvml_info(index: int = 0) -> dict:
    try:
        import pynvml as nv
        nv.nvmlInit()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    h = nv.nvmlDeviceGetHandleByIndex(index)

    def g(fn, *a):
        try:
            v = fn(*a)
            return v.decode() if isinstance(v, bytes) else v
        except Exception:  # noqa: BLE001
            return None

    cuda_drv = g(nv.nvmlSystemGetCudaDriverVersion)
    mem = g(nv.nvmlDeviceGetMemoryInfo, h)
    return {
        "nombre": g(nv.nvmlDeviceGetName, h),
        "driver": g(nv.nvmlSystemGetDriverVersion),
        "cuda_driver": f"{cuda_drv // 1000}.{cuda_drv % 1000 // 10}" if cuda_drv else None,
        "vram_total_mib": mem.total // 2**20 if mem else None,
        "vram_usada_mib": mem.used // 2**20 if mem else None,
        "pstate": g(nv.nvmlDeviceGetPerformanceState, h),
        "sm_mhz_actual": g(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
        "sm_mhz_max": g(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM),
        "mem_mhz_max": g(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_MEM),
        "potencia_w": (g(nv.nvmlDeviceGetPowerUsage, h) or 0) / 1000,
        "limite_potencia_w": (g(nv.nvmlDeviceGetEnforcedPowerLimit, h) or 0) / 1000,
        "temperatura_c": g(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
        "pcie_gen_actual": g(nv.nvmlDeviceGetCurrPcieLinkGeneration, h),
        "pcie_ancho_actual": g(nv.nvmlDeviceGetCurrPcieLinkWidth, h),
        "pcie_gen_max": g(nv.nvmlDeviceGetMaxPcieLinkGeneration, h),
        "persistencia": g(nv.nvmlDeviceGetPersistenceMode, h),
    }


def cuda_info(index: int = 0) -> dict:
    try:
        import torch
    except ImportError as e:
        return {"error": str(e)}
    d = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
         "disponible": torch.cuda.is_available()}
    if d["disponible"]:
        p = torch.cuda.get_device_properties(index)
        d.update({
            "nombre": p.name,
            "vram_total_mib": p.total_memory // 2**20,
            "capacidad_computo": f"{p.major}.{p.minor}",
            "multiprocesadores_sm": p.multi_processor_count,
            "arquitecturas_compiladas": torch.cuda.get_arch_list(),
        })
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    run = results_dir(a.out)
    data = {"equipo": host_info(), "nvml": nvml_info(a.gpu), "cuda": cuda_info(a.gpu)}
    write_json(run / "gpu_info.json", data)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

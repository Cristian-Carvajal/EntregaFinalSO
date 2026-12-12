"""Punto 3 de la propuesta · Acceso a CUDA y a la VRAM.

Consulta la GPU por CUDA, reserva --gib GiB de VRAM, los mantiene --seconds segundos
(para verlos en nvitop) y los libera. Registra la VRAM usada según el driver (NVML)
en cada momento y si el proceso aparece en la lista de procesos de la GPU.

Salidas en <corrida>/: vram.json (resumen), vram_telemetria.csv (VRAM, reloj,
potencia y temperatura cada 0,2 s) y vram_phases.jsonl (marcas de tiempo de cada fase).
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from common import Phases, host_info, results_dir, write_json
from telemetry import Telemetry

MiB, GiB = 2**20, 2**30


def nvml():
    import pynvml as nv
    nv.nvmlInit()
    return nv, nv.nvmlDeviceGetHandleByIndex(0)


def used_mib(nv, h):
    return nv.nvmlDeviceGetMemoryInfo(h).used // MiB


def my_process(nv, h):
    """VRAM de este proceso según la lista de procesos del driver (None si el driver no la expone)."""
    try:
        procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
    except Exception:  # noqa: BLE001
        return {"lista_disponible": False}
    mine = [p for p in procs if p.pid == os.getpid()]
    mem = getattr(mine[0], "usedGpuMemory", None) if mine else None
    return {"lista_disponible": True, "procesos_en_gpu": len(procs), "este_proceso_listado": bool(mine),
            "vram_de_este_proceso_mib": mem // MiB if isinstance(mem, int) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--gib", type=float, default=2.0, help="GiB a reservar")
    ap.add_argument("--seconds", type=float, default=15, help="segundos que se mantiene la reserva")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no está disponible: este punto requiere GPU NVIDIA.")
    run = results_dir(a.out)
    nv, h = nvml()
    ph = Phases(run, "vram")
    res = {"equipo": host_info(), "gib_pedidos": a.gib}

    with Telemetry(run / "vram_telemetria.csv", 0.2):
        time.sleep(1)                                   # línea base antes de tocar la GPU
        res["vram_usada_antes_mib"] = used_mib(nv, h)

        t0 = time.time()
        p = torch.cuda.get_device_properties(0)         # consulta por CUDA: crea el contexto
        libre, total = torch.cuda.mem_get_info()
        ph.mark("contexto", t0, time.time())
        res.update({"gpu": p.name, "capacidad_computo": f"{p.major}.{p.minor}", "sm": p.multi_processor_count,
                    "vram_total_cuda_mib": total // MiB, "vram_libre_cuda_mib": libre // MiB,
                    "vram_usada_con_contexto_mib": used_mib(nv, h)})
        print(f"{p.name} · CC {p.major}.{p.minor} · {p.multi_processor_count} SM · "
              f"VRAM libre {libre // MiB} de {total // MiB} MiB")

        t0 = time.perf_counter()
        t0w = time.time()
        x = torch.empty(int(a.gib * GiB), dtype=torch.uint8, device="cuda")
        x.fill_(1)                                       # escribir la memoria para que quede respaldada
        torch.cuda.synchronize()
        res["t_reserva_s"] = round(time.perf_counter() - t0, 4)
        ph.mark("reserva", t0w, time.time())
        res["vram_usada_reservado_mib"] = used_mib(nv, h)
        res["proceso_con_reserva"] = my_process(nv, h)
        print(f"Reservados {a.gib} GiB en {res['t_reserva_s']:.3f} s → VRAM usada "
              f"{res['vram_usada_reservado_mib']} MiB. Manteniendo {a.seconds:.0f} s (mírelo en nvitop)...")

        t0 = time.time()
        time.sleep(a.seconds)
        ph.mark("mantener", t0, time.time())

        t0 = time.time()
        del x
        torch.cuda.empty_cache()                         # devuelve la memoria al driver
        torch.cuda.synchronize()
        ph.mark("liberar", t0, time.time())
        time.sleep(1)
        res["vram_usada_liberado_mib"] = used_mib(nv, h)
        res["proceso_tras_liberar"] = my_process(nv, h)
        print(f"Liberado → VRAM usada {res['vram_usada_liberado_mib']} MiB "
              f"(el contexto CUDA sigue abierto hasta que el proceso termina)")
        time.sleep(1)

    res["contexto_cuda_mib"] = res["vram_usada_con_contexto_mib"] - res["vram_usada_antes_mib"]
    res["incremento_por_reserva_mib"] = res["vram_usada_reservado_mib"] - res["vram_usada_con_contexto_mib"]
    write_json(run / "vram.json", res)
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

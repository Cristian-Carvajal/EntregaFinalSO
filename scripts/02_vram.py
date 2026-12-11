"""E2 · Memoria de la GPU (VRAM) y transferencias CPU↔GPU.

Subcomandos:
  hold       reserva N GiB, los mantiene S segundos y los libera (demostración con nvitop).
  alloc      reserva bloques hasta un tope o hasta que el driver niega memoria (OOM);
             compara lo pedido por el proceso con lo que reporta el driver (NVML).
  bandwidth  ancho de banda host→device y device→host con memoria paginable y con
             memoria fijada (pinned / page-locked).
  all        alloc + bandwidth.

Concepto de SO: la copia por DMA necesita páginas físicas que el kernel no mueva ni
desaloje. Con memoria paginable el driver copia primero a un búfer fijado intermedio;
con memoria fijada la GPU lee las páginas directamente.
"""
from __future__ import annotations

import argparse
import time

import torch

from common import Phases, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry

MiB = 2**20
GiB = 2**30


def nvml_used_mib(index=0):
    try:
        import pynvml as nv
        nv.nvmlInit()
        return nv.nvmlDeviceGetMemoryInfo(nv.nvmlDeviceGetHandleByIndex(index)).used // MiB
    except Exception:  # noqa: BLE001
        return None


def cmd_hold(a, run):
    before = nvml_used_mib()
    torch.cuda.init()
    ctx = nvml_used_mib()
    print(f"VRAM usada antes: {before} MiB | tras crear el contexto CUDA: {ctx} MiB")
    t0 = time.time()
    x = torch.empty(int(a.gib * GiB), dtype=torch.uint8, device="cuda")
    x.fill_(1)  # tocar la memoria para que quede respaldada
    torch.cuda.synchronize()
    held = nvml_used_mib()
    print(f"Reservados {a.gib} GiB en {time.time() - t0:.3f}s → VRAM usada: {held} MiB. "
          f"Manteniendo {a.seconds}s (mírelo en nvitop)...")
    time.sleep(a.seconds)
    del x
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after = nvml_used_mib()
    print(f"Liberado → VRAM usada: {after} MiB")
    write_json(run / "vram_hold.json", {"gib": a.gib, "antes_mib": before, "contexto_mib": ctx,
                                        "reservado_mib": held, "liberado_mib": after})


def cmd_alloc(a, run):
    out = run / "vram_alloc.csv"
    before = nvml_used_mib()
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    ctx = nvml_used_mib()
    blocks, step = [], int(a.step_mib * MiB)
    total, oom = 0, None
    limit = a.max_gib * GiB if a.max_gib else float("inf")
    while total + step <= limit:
        t0 = time.perf_counter()
        try:
            b = torch.empty(step, dtype=torch.uint8, device="cuda")
            b.fill_(1)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError as e:
            oom = str(e).splitlines()[0]
            break
        dt = time.perf_counter() - t0
        blocks.append(b)
        total += step
        append_csv(out, {"pedido_mib": total // MiB, "torch_reservado_mib": torch.cuda.memory_reserved() // MiB,
                         "nvml_usado_mib": nvml_used_mib(), "t_bloque_ms": round(dt * 1e3, 3)})
    peak = nvml_used_mib()
    del blocks
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res = {"antes_mib": before, "contexto_cuda_mib": ctx, "overhead_contexto_mib": (ctx or 0) - (before or 0),
           "maximo_pedido_mib": total // MiB, "nvml_pico_mib": peak, "nvml_tras_liberar_mib": nvml_used_mib(),
           "oom": oom}
    write_json(run / "vram_alloc_resumen.json", res)
    print(res)


def _copy_gbs(dst, src, reps):
    """Ancho de banda (GB/s) de dst.copy_(src) en cada repetición, tras 2 de calentamiento.

    Origen y destino se reservan y se tocan antes de medir: así no se cuentan los fallos
    de página de la primera escritura ni el costo de reservar memoria.
    """
    times = []
    for _ in range(reps + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    nbytes = src.numel() * src.element_size()
    return [nbytes / t / 1e9 for t in times[2:]]


def cmd_bandwidth(a, run):
    out = run / "vram_bandwidth.csv"
    phases = Phases(run, "vram_bandwidth")
    for mib in a.sizes_mib:
        n = int(mib * MiB)
        dev = torch.ones(n, dtype=torch.uint8, device="cuda")
        host = {"paginable": torch.ones(n, dtype=torch.uint8)}
        try:
            host["fijada"] = torch.ones(n, dtype=torch.uint8).pin_memory()
        except RuntimeError as e:
            print(f"No se pudo fijar {mib} MiB: {e}")
        for mem, buf in host.items():
            for direction, dst, src in (("H2D", dev, buf), ("D2H", buf, dev)):
                t0 = time.time()
                d = describe(_copy_gbs(dst, src, a.reps))
                phases.mark(f"{direction}-{mem}-{mib}MiB", t0, time.time())
                append_csv(out, {"direccion": direction, "memoria_host": mem, "tam_mib": mib,
                                 "gbs_mediana": round(d["mediana"], 3), "gbs_q1": round(d["q1"], 3),
                                 "gbs_q3": round(d["q3"], 3), "n": d["n"]})
                print(f"{direction} {mem:9s} {mib:5d} MiB: {d['mediana']:.2f} GB/s (IQR {d['iqr']:.2f})")
        del dev, host
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["hold", "alloc", "bandwidth", "all"], nargs="?", default="all")
    ap.add_argument("--out")
    ap.add_argument("--gib", type=float, default=2.0, help="hold: GiB a reservar")
    ap.add_argument("--seconds", type=float, default=15, help="hold: segundos a mantener")
    ap.add_argument("--step-mib", type=float, default=256, help="alloc: tamaño de bloque")
    ap.add_argument("--max-gib", type=float, default=0, help="alloc: tope (0 = hasta OOM)")
    ap.add_argument("--sizes-mib", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA no está disponible: este experimento requiere GPU NVIDIA.")
    run = results_dir(a.out)
    write_json(run / "vram_equipo.json", host_info())
    if a.cmd == "hold":
        return cmd_hold(a, run)
    with Telemetry(run / f"vram_{a.cmd}_telemetria.csv", 0.2):
        if a.cmd in ("alloc", "all"):
            cmd_alloc(a, run)
        if a.cmd in ("bandwidth", "all"):
            cmd_bandwidth(a, run)


if __name__ == "__main__":
    main()

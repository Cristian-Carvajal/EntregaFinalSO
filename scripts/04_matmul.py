"""Punto 4 de la propuesta · La misma multiplicación de matrices en CPU, en GPU y con Tensor Cores.

Para cada tamaño N y cada caso mide el tiempo de C = A·B (matrices N×N) con
calentamiento y repeticiones, y calcula GFLOP/s = 2·N³ / t.

Casos:
  cpu-fp32        CPU, PyTorch con todos los hilos (línea base).
  gpu-fp32        GPU, núcleos CUDA en FP32 estricto (sin TF32).
  gpu-tf32        GPU, Tensor Cores con entradas FP32 redondeadas a TF32. Requiere
                  arquitectura Ampere o posterior (capacidad de cómputo ≥ 8.0): se omite
                  en GPU anteriores.
  gpu-fp16        GPU, media precisión: en GPU con Tensor Cores, cuBLAS los usa.
  gpu-fp32+copia  gpu-fp32 contando las copias de A y B a la GPU y de C de vuelta: el
                  costo completo de mandar el trabajo a la GPU.

La telemetría registra reloj, potencia, temperatura y uso de CPU en cada fase.
También se mide el error de cada precisión frente a FP64 en CPU (N=1024).
"""
from __future__ import annotations

import argparse
import csv
import time

import torch

from common import Phases, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry, load, summarize


def bench(fn, reps, warmup, sync):
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return times


def set_tf32(on: bool):
    # API de PyTorch ≥ 2.9; la anterior (allow_tf32) va a quedar obsoleta y no se mezclan
    torch.backends.cuda.matmul.fp32_precision = "tf32" if on else "ieee"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cases", nargs="+",
                    default=["cpu-fp32", "gpu-fp32", "gpu-tf32", "gpu-fp16", "gpu-fp32+copia"])
    a = ap.parse_args()

    run = results_dir(a.out)
    gpu = torch.cuda.is_available()
    cc = torch.cuda.get_device_capability(0) if gpu else None
    tf32_ok = bool(cc and cc[0] >= 8)
    meta = {"equipo": host_info(), "torch": torch.__version__, "hilos_cpu": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if gpu else None,
            "capacidad_computo": f"{cc[0]}.{cc[1]}" if cc else None, "tf32_soportado": tf32_ok,
            "reps": a.reps, "warmup": a.warmup}
    write_json(run / "matmul_meta.json", meta)
    if "gpu-tf32" in a.cases and not tf32_ok:
        print("gpu-tf32 se omite: TF32 requiere capacidad de cómputo ≥ 8.0 (Ampere o posterior).")
    out = run / "matmul.csv"
    tel = run / "matmul_telemetria.csv"
    phases = Phases(run, "matmul")
    sync_gpu = torch.cuda.synchronize if gpu else (lambda: None)

    with Telemetry(tel, 0.1):
        for n in a.sizes:
            for case in a.cases:
                if (case.startswith("gpu") and not gpu) or (case == "gpu-tf32" and not tf32_ok):
                    continue
                if gpu:
                    set_tf32(case == "gpu-tf32")
                dtype = torch.float16 if case == "gpu-fp16" else torch.float32
                torch.manual_seed(0)
                A_h, B_h = torch.randn(n, n), torch.randn(n, n)
                if case == "cpu-fp32":
                    fn, sync = (lambda: torch.mm(A_h, B_h)), (lambda: None)
                elif case == "gpu-fp32+copia":
                    def fn():
                        return torch.mm(A_h.to("cuda"), B_h.to("cuda")).to("cpu")
                    sync = sync_gpu
                else:
                    A, B = A_h.to("cuda", dtype), B_h.to("cuda", dtype)
                    fn, sync = (lambda: torch.mm(A, B)), sync_gpu
                try:
                    t0 = time.time()
                    times = bench(fn, a.reps, a.warmup, sync)
                    t1 = time.time()
                except torch.cuda.OutOfMemoryError:
                    print(f"N={n} {case}: sin memoria en la GPU, se omite")
                    torch.cuda.empty_cache()
                    continue
                phases.mark(f"{case}-{n}", t0, t1, caso=case, n=n)
                d = describe(times)
                gflops = 2 * n**3 / d["mediana"] / 1e9
                row = {"caso": case, "n": n, "t_mediana_ms": round(d["mediana"] * 1e3, 3),
                       "t_q1_ms": round(d["q1"] * 1e3, 3), "t_q3_ms": round(d["q3"] * 1e3, 3),
                       "reps": d["n"], "gflops": round(gflops, 1), "t_ini": t0, "t_fin": t1}
                append_csv(out, row)
                print(f"N={n:5d} {case:15s} {row['t_mediana_ms']:10.2f} ms  {gflops:9.1f} GFLOP/s")
                if gpu:
                    torch.cuda.empty_cache()

        # Error de cada precisión frente a FP64 en CPU (N=1024)
        if gpu:
            torch.manual_seed(0)
            A_h, B_h = torch.randn(1024, 1024), torch.randn(1024, 1024)
            ref = torch.mm(A_h.double(), B_h.double())
            err = {}
            for name, dt, tf in (("gpu-fp32", torch.float32, False), ("gpu-tf32", torch.float32, True),
                                 ("gpu-fp16", torch.float16, False)):
                if name == "gpu-tf32" and not tf32_ok:
                    continue
                set_tf32(tf)
                C = torch.mm(A_h.to("cuda", dt), B_h.to("cuda", dt)).double().cpu()
                err[name] = float(((C - ref).abs().max() / ref.abs().max()).item())
            set_tf32(False)
            write_json(run / "matmul_error_numerico.json", err)
            print("Error relativo máximo frente a FP64:", err)

    # Potencia, energía, reloj y ciclos estimados por fase, desde la telemetría
    rows = list(csv.DictReader(open(out)))
    trows = load(tel)
    for r in rows:
        s = summarize(tel, float(r["t_ini"]), float(r["t_fin"]), trows)
        r.update({k: s.get(k) for k in ("gpu_w_media", "sm_mhz_media", "gpu_temp_max", "gpu_util_media",
                                         "cpu_util_media", "cpu_mhz_media", "cpu_temp_max", "cpu_energia_j")})
    with open(run / "matmul_con_telemetria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

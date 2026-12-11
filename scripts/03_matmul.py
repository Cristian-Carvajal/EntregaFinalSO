"""E3 · Multiplicación de matrices: CPU contra GPU (FP32 y FP16).

Para cada tamaño N y cada dispositivo/precisión mide el tiempo de C = A·B con
calentamiento y R repeticiones, y calcula GFLOP/s = 2·N³ / t.

Casos:
  cpu-fp32          línea base, PyTorch con todos los hilos de la CPU.
  gpu-fp32          núcleos CUDA, TF32 desactivado (FP32 estricto).
  gpu-fp16          media precisión; en GPU con Tensor Cores (Volta y posteriores con
                    ellos) cuBLAS los usa. La serie GTX 16 no tiene Tensor Cores.
  gpu-fp32+copia    incluye copiar A y B a la GPU y C de vuelta: costo real de "mandar
                    trabajo" a la GPU; muestra el tamaño a partir del cual conviene.

La telemetría registra relojes, potencia y temperatura en cada fase.
"""
from __future__ import annotations

import argparse
import time

import torch

from common import Phases, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry, summarize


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--cpu-max", type=int, default=4096, help="tamaño máximo a medir en CPU")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cases", nargs="+", default=["cpu-fp32", "gpu-fp32", "gpu-fp16", "gpu-fp32+copia"])
    ap.add_argument("--threads", type=int, default=0, help="hilos de CPU (0 = valor por defecto)")
    a = ap.parse_args()

    run = results_dir(a.out)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.is_available()
    meta = {"equipo": host_info(), "torch": torch.__version__, "hilos_cpu": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if gpu else None, "tf32": False,
            "reps": a.reps, "warmup": a.warmup}
    write_json(run / "matmul_meta.json", meta)
    out = run / "matmul.csv"
    tel = run / "matmul_telemetria.csv"
    phases = Phases(run, "matmul")
    sync_gpu = torch.cuda.synchronize if gpu else (lambda: None)

    with Telemetry(tel, 0.1):
        for n in a.sizes:
            for case in a.cases:
                if case.startswith("gpu") and not gpu:
                    continue
                if case.startswith("cpu") and n > a.cpu_max:
                    continue
                dtype = torch.float16 if "fp16" in case else torch.float32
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
                       "t_min_ms": round(d["min"] * 1e3, 3), "reps": d["n"], "gflops": round(gflops, 1),
                       "t_ini": t0, "t_fin": t1}
                append_csv(out, row)
                print(f"N={n:5d} {case:15s} {row['t_mediana_ms']:10.2f} ms  {gflops:9.1f} GFLOP/s")
                if gpu:
                    torch.cuda.empty_cache()

        # Error numérico de FP16 frente a FP32 (referencia en CPU, N=1024)
        if gpu and "gpu-fp16" in a.cases:
            torch.manual_seed(0)
            A_h, B_h = torch.randn(1024, 1024), torch.randn(1024, 1024)
            ref = torch.mm(A_h.double(), B_h.double())
            err = {}
            for name, dt in (("gpu-fp32", torch.float32), ("gpu-fp16", torch.float16)):
                C = torch.mm(A_h.to("cuda", dt), B_h.to("cuda", dt)).double().cpu()
                err[name] = float(((C - ref).abs().max() / ref.abs().max()).item())
            write_json(run / "matmul_error_numerico.json", err)
            print("Error relativo máximo frente a FP64:", err)

    # Energía y ciclos estimados por fase, a partir de la telemetría
    import csv
    rows = list(csv.DictReader(open(out)))
    from telemetry import load
    trows = load(tel)
    for r in rows:
        s = summarize(tel, float(r["t_ini"]), float(r["t_fin"]), trows)
        r.update({k: s.get(k) for k in ("gpu_w_media", "gpu_energia_j", "sm_mhz_media", "sm_ciclos_est",
                                         "gpu_temp_max", "cpu_util_media", "cpu_mhz_media", "cpu_temp_max",
                                         "cpu_energia_j")})
    with open(run / "matmul_con_telemetria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

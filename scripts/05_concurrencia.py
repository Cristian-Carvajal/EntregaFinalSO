"""E5 · Peticiones concurrentes al servidor de Ollama.

Lanza C hilos clientes que envían su petición al mismo tiempo (una barrera los
sincroniza) y mide:
  - latencia de cada petición y tiempo al primer token,
  - rendimiento agregado = tokens generados por todos / tiempo de pared del lote.

El servidor atiende hasta OLLAMA_NUM_PARALLEL peticiones a la vez por modelo; las
demás esperan en una cola. Ese valor se fija al iniciar el servidor; indíquelo con
--server-parallel para que quede registrado en los resultados.
"""
from __future__ import annotations

import argparse
import json
import threading
import time

import ollama_client as oc
from common import ROOT, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry, load, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--host", default=oc.HOST)
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--num-predict", type=int, default=128)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--mode", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--server-parallel", default="desconocido",
                    help="valor de OLLAMA_NUM_PARALLEL con que se inició el servidor")
    a = ap.parse_args()
    if not oc.version(a.host):
        raise SystemExit(f"No hay servidor Ollama en {a.host}.")
    run = results_dir(a.out)
    prompts = json.load(open(ROOT / "config" / "prompts_llm.json", encoding="utf-8"))["prompts"]
    opts = {"num_predict": a.num_predict, "num_ctx": a.num_ctx, "temperature": 0, "seed": 42}
    if a.mode == "cpu":
        opts["num_gpu"] = 0
    write_json(run / "concurrencia_meta.json", {"equipo": host_info(), "ollama": oc.version(a.host),
                                                 "args": vars(a), "opciones": opts})
    out = run / "concurrencia.csv"
    lotes = run / "concurrencia_lotes.csv"
    tel = run / "concurrencia_telemetria.csv"

    oc.generate(a.model, "Hola", {**opts, "num_predict": 8}, a.host)  # carga previa
    with Telemetry(tel, 0.2):
        for c in a.clients:
            for rep in range(a.reps):
                barrier = threading.Barrier(c)
                results = [None] * c

                def worker(i):
                    barrier.wait()  # todos los hilos salen juntos
                    p = prompts[i % len(prompts)]
                    results[i] = oc.generate(a.model, p["texto"], opts, a.host)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
                t0 = time.time()
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                t1 = time.time()
                tokens = sum(r["tokens_gen"] for r in results)
                for i, r in enumerate(results):
                    append_csv(out, {"clientes": c, "rep": rep, "cliente": i,
                                     **{k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in r.items() if k != "texto"}})
                s = summarize(tel, t0, t1, load(tel))
                lote = {"clientes": c, "rep": rep, "wall_s": round(t1 - t0, 3), "tokens_total": tokens,
                        "tok_s_agregado": round(tokens / (t1 - t0), 2),
                        "latencia_mediana_s": round(describe([r["wall_s"] for r in results])["mediana"], 3),
                        "latencia_max_s": round(max(r["wall_s"] for r in results), 3),
                        "ttft_max_s": round(max(r["ttft_s"] or 0 for r in results), 3),
                        "tok_s_por_cliente_mediana": round(describe([r["tok_s_gen"] for r in results])["mediana"], 2),
                        "gpu_w_media": s.get("gpu_w_media"), "gpu_energia_j": s.get("gpu_energia_j"),
                        "server_parallel": a.server_parallel, "t_ini": t0, "t_fin": t1}
                append_csv(lotes, lote)
                print(f"C={c} rep {rep}: {lote['tok_s_agregado']:.1f} tok/s agregado, "
                      f"latencia mediana {lote['latencia_mediana_s']:.2f}s, máx {lote['latencia_max_s']:.2f}s")
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

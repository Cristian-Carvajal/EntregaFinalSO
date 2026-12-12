"""Punto 5 de la propuesta · Modelo de IA local con Ollama: GPU contra CPU.

Para cada modelo (por defecto llama3.2:3b y gemma3:4b) y cada modo:
  gpu   Ollama decide cuántas capas del modelo caben en la VRAM.
  cpu   num_gpu=0: ninguna capa en la GPU (línea base).

Por petición guarda tokens/s de generación y de lectura del prompt, tiempo al primer
token y la memoria del modelo según /api/ps (lo mismo que muestra 'ollama ps': tamaño,
parte en VRAM y % en GPU). Desde la telemetría agrega reloj, potencia, temperatura,
uso de CPU y julios por token.
"""
from __future__ import annotations

import argparse
import csv
import json

import ollama_client as oc
from common import ROOT, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry, load, summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--host", default=oc.HOST)
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "gemma3:4b"])
    ap.add_argument("--modes", nargs="+", default=["gpu", "cpu"], choices=["gpu", "cpu"])
    ap.add_argument("--reps", type=int, default=3, help="repeticiones de cada prompt")
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts", default=str(ROOT / "config" / "prompts_llm.json"))
    ap.add_argument("--pull", action="store_true", help="descargar los modelos si faltan")
    a = ap.parse_args()

    ver = oc.version(a.host)
    if not ver:
        raise SystemExit(f"No hay servidor Ollama en {a.host}. Inícielo con 'ollama serve' o systemctl.")
    run = results_dir(a.out)
    prompts = json.load(open(a.prompts, encoding="utf-8"))["prompts"]
    base_opts = {"num_predict": a.num_predict, "num_ctx": a.num_ctx, "seed": a.seed, "temperature": 0}
    write_json(run / "ollama_meta.json", {"equipo": host_info(), "ollama": ver, "args": vars(a),
                                          "opciones_base": base_opts})
    out = run / "ollama.csv"
    tel = run / "ollama_telemetria.csv"

    with Telemetry(tel, 0.2):
        for model in a.models:
            if a.pull:
                oc.pull(model, a.host)
            for mode in a.modes:
                opts = {**base_opts, **({"num_gpu": 0} if mode == "cpu" else {})}
                oc.unload(model, a.host)                 # cada modo empieza con el modelo descargado
                warm = oc.generate(model, "Hola", {**opts, "num_predict": 8}, a.host)
                mem = oc.loaded_info(model, a.host)      # equivalente a 'ollama ps'
                print(f"\n{model} [{mode}] carga {warm['load_s']:.2f} s | modelo {mem.get('size_mib')} MiB, "
                      f"{mem.get('size_vram_mib')} MiB en VRAM ({mem.get('pct_gpu')} % en GPU)")
                for rep in range(a.reps):
                    for p in prompts:
                        r = oc.generate(model, p["texto"], opts, a.host)
                        row = {"modelo": model, "modo": mode, "rep": rep, "prompt": p["id"],
                               "carga_s": round(warm["load_s"], 3),
                               **{k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in r.items() if k != "texto"},
                               **mem}
                        append_csv(out, row)
                        print(f"  rep {rep} {p['id']}: {row['tok_s_gen'] or 0:.1f} tokens/s, "
                              f"{row['tokens_gen']} tokens, primer token {row['ttft_s'] or 0:.2f} s")
            oc.unload(model, a.host)

    # Telemetría por petición: reloj, potencia, temperatura, energía y J/token
    trows = load(tel)
    rows = list(csv.DictReader(open(out)))
    for r in rows:
        s = summarize(tel, float(r["t_ini"]), float(r["t_fin"]), trows)
        r.update({k: s.get(k) for k in ("gpu_w_media", "gpu_energia_j", "sm_mhz_media", "gpu_temp_max",
                                         "gpu_util_media", "cpu_util_media", "cpu_mhz_media", "cpu_temp_max",
                                         "cpu_energia_j")})
        tok = int(r["tokens_gen"] or 0)
        r["gpu_j_por_token"] = round(s["gpu_energia_j"] / tok, 4) if s.get("gpu_energia_j") and tok else None
        r["cpu_j_por_token"] = round(s["cpu_energia_j"] / tok, 4) if s.get("cpu_energia_j") and tok else None
    with open(run / "ollama_con_telemetria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nResumen (mediana de tokens/s de generación):")
    groups = {}
    for r in rows:
        groups.setdefault((r["modelo"], r["modo"]), []).append(float(r["tok_s_gen"]))
    for (m, c), v in groups.items():
        d = describe(v)
        print(f"  {m:14s} {c:4s} {d['mediana']:8.1f} tokens/s  (IQR {d['iqr']:.1f}, n={d['n']})")
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

"""E4 · Inferencia de un modelo de lenguaje local con Ollama: GPU contra CPU.

Configuraciones (se combinan en una corrida):
  --modes gpu cpu       gpu: Ollama decide cuántas capas caben en la VRAM.
                        cpu: num_gpu=0, ninguna capa en la GPU (línea base).
  --layers 0 8 16 ...   E4b · descarga parcial: num_gpu = número de capas en la GPU;
                        el resto se calcula en la CPU desde la RAM.
  --threads 1 2 4 8     E4c · escalamiento en CPU: num_gpu=0 y num_thread=T.

Por cada petición guarda tokens/s de generación y de lectura del prompt, tiempo al
primer token, tiempo de carga, memoria del modelo (RAM/VRAM según /api/ps) y, desde la
telemetría, potencia media, energía y julios por token.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import ollama_client as oc
from common import ROOT, append_csv, describe, host_info, results_dir, write_json
from telemetry import Telemetry, load, summarize


def drop_caches() -> bool:
    """Escribe 3 en /proc/sys/vm/drop_caches: el kernel descarta la caché de páginas.

    Así la siguiente carga del modelo lee el archivo desde el disco y no desde la RAM.
    """
    import subprocess
    r = subprocess.run("sync && sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'", shell=True)
    if r.returncode != 0:
        print("  (no se pudo vaciar la caché: requiere sudo sin contraseña o ejecutar 'sudo -v' antes)")
    return r.returncode == 0


def configs(a, model):
    out = []
    for m in a.modes:
        out.append({"config": m, "options": {} if m == "gpu" else {"num_gpu": 0}})
    if a.layers:
        total = oc.n_layers(model, a.host)
        layers = sorted(set(a.layers + ([total] if total else [])))
        for L in layers:
            if total and L > total:
                continue
            out.append({"config": f"capas-{L}/{total}", "options": {"num_gpu": L}})
    for T in a.threads or []:
        out.append({"config": f"cpu-{T}hilos", "options": {"num_gpu": 0, "num_thread": T}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--tag", default="llm", help="prefijo de los archivos de salida")
    ap.add_argument("--host", default=oc.HOST)
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b"])
    ap.add_argument("--modes", nargs="*", default=["gpu", "cpu"])
    ap.add_argument("--layers", type=int, nargs="*", default=[])
    ap.add_argument("--threads", type=int, nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=3, help="repeticiones de cada prompt")
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts", default=str(ROOT / "config" / "prompts_llm.json"))
    ap.add_argument("--pull", action="store_true", help="descargar los modelos si faltan")
    ap.add_argument("--frio", action="store_true",
                    help="vaciar la caché de páginas del kernel antes de cada carga (sudo) para medir la carga en frío")
    a = ap.parse_args()

    ver = oc.version(a.host)
    if not ver:
        raise SystemExit(f"No hay servidor Ollama en {a.host}. Inícielo con 'ollama serve' o systemctl.")
    run = results_dir(a.out)
    prompts = json.load(open(a.prompts, encoding="utf-8"))["prompts"]
    base_opts = {"num_predict": a.num_predict, "num_ctx": a.num_ctx, "seed": a.seed, "temperature": 0}
    write_json(run / f"{a.tag}_meta.json", {"equipo": host_info(), "ollama": ver, "args": vars(a),
                                             "opciones_base": base_opts})
    out = run / f"{a.tag}.csv"
    tel = run / f"{a.tag}_telemetria.csv"

    with Telemetry(tel, 0.2):
        for model in a.models:
            if a.pull:
                oc.pull(model, a.host)
            for cfg in configs(a, model):
                opts = {**base_opts, **cfg["options"]}
                oc.unload(model, a.host)
                frio = drop_caches() if a.frio else False
                warm = oc.generate(model, "Hola", {**opts, "num_predict": 8}, a.host)
                mem = oc.loaded_info(model, a.host)
                print(f"\n{model} [{cfg['config']}] carga {warm['load_s']:.2f}s | "
                      f"modelo {mem.get('size_mib')} MiB, {mem.get('size_vram_mib')} MiB en VRAM "
                      f"({mem.get('pct_gpu')}% en GPU)")
                for rep in range(a.reps):
                    for p in prompts:
                        r = oc.generate(model, p["texto"], opts, a.host)
                        row = {"modelo": model, "config": cfg["config"],
                               "num_gpu": cfg["options"].get("num_gpu", "auto"),
                               "num_thread": cfg["options"].get("num_thread", "auto"),
                               "rep": rep, "prompt": p["id"], "carga_s_inicial": round(warm["load_s"], 3),
                               "carga_en_frio": frio,
                               **{k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in r.items() if k != "texto"},
                               **mem}
                        append_csv(out, row)
                        print(f"  rep {rep} {p['id']}: {row['tok_s_gen'] or 0:.1f} tok/s gen, "
                              f"{row['tokens_gen']} tokens, TTFT {row['ttft_s'] or 0:.2f}s")
            oc.unload(model, a.host)

    # Unir telemetría por petición: potencia, energía y J/token
    trows = load(tel)
    rows = list(csv.DictReader(open(out)))
    for r in rows:
        s = summarize(tel, float(r["t_ini"]), float(r["t_fin"]), trows)
        r.update({k: s.get(k) for k in ("gpu_w_media", "gpu_energia_j", "sm_mhz_media", "sm_ciclos_est",
                                         "gpu_temp_max", "gpu_util_media", "vram_mib_max", "cpu_util_media",
                                         "cpu_mhz_media", "cpu_temp_max", "cpu_energia_j")})
        tok = int(r["tokens_gen"] or 0)
        r["gpu_j_por_token"] = round(s["gpu_energia_j"] / tok, 4) if s.get("gpu_energia_j") and tok else None
        r["cpu_j_por_token"] = round(s["cpu_energia_j"] / tok, 4) if s.get("cpu_energia_j") and tok else None
    with open(run / f"{a.tag}_con_telemetria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nResumen (mediana de tokens/s de generación):")
    groups = {}
    for r in rows:
        groups.setdefault((r["modelo"], r["config"]), []).append(float(r["tok_s_gen"]))
    for (m, c), v in groups.items():
        d = describe(v)
        print(f"  {m:20s} {c:16s} {d['mediana']:8.1f} tok/s  (IQR {d['iqr']:.1f}, n={d['n']})")
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

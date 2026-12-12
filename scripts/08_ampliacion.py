"""Ampliación · Cuatro preguntas que quedaron abiertas en los puntos 2, 4, 5 y 7.

  ioctl    ¿cuántas llamadas al driver cuesta cada multiplicación en la GPU? (strace, solo WSL2 o Linux)
  copias   ¿por qué cuesta copiar? Memoria nueva, reutilizada y fijada (pinned), con fallos de página
  capas    ¿decide la VRAM? El mismo modelo y equipo; solo cambia num_gpu (capas en la GPU)
  razonar  ¿influye la instrucción del punto 7? Las mismas 20 tareas, sin y con razonamiento previo

Uso:
  python scripts/08_ampliacion.py ioctl copias capas razonar --out results/<carpeta>
  python scripts/08_ampliacion.py razonar --nube gemini-3.5-flash-lite --out results/<carpeta>

'razonar' continúa una medición interrumpida: no repite lo que ya está en razonar.csv.
"""
import argparse
import collections
import csv
import importlib
import json
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ollama_client as oc
from common import ROOT, append_csv, describe, host_info, load_env, results_dir, write_json

# include/uapi/misc/d3dkmthk.h de microsoft/WSL2-Linux-Kernel
DXG = {0x34: "SUBMITCOMMANDTOHWQUEUE", 0x35: "SUBMITSIGNALSYNCOBJECTSTOHWQUEUE",
       0x36: "SUBMITWAITFORSYNCOBJECTSTOHWQUEUE", 0x06: "CREATEALLOCATION", 0x0B: "MAKERESIDENT",
       0x0C: "MAPGPUVIRTUALADDRESS"}


def p_ioctl(run, a):
    if not shutil.which("strace"):
        print("ioctl: falta strace, se omite")
        return
    for rep in range(a.reps):
        for n in (0, 1000, 2000, 5000):
            prog = ("import torch; a=torch.randn(512,512,device='cuda'); c=torch.empty_like(a)\n"
                    f"for _ in range({n}): torch.mm(a,a,out=c)\ntorch.cuda.synchronize()")
            with tempfile.NamedTemporaryFile("r") as f:
                subprocess.run(["strace", "-f", "-y", "-e", "trace=ioctl", "-o", f.name, sys.executable, "-c", prog],
                               check=True)
                lineas = [l for l in open(f.name, errors="replace") if re.search(r"ioctl\(\d+</dev/(nvidia|dxg)", l)]
            cod = collections.Counter(int(m.group(1), 16) for l in lineas
                                      if (m := re.search(r"_IOC\([^,]*, 0x47, (0x[0-9a-f]+)", l)))
            row = {"rep": rep, "multiplicaciones": n, "ioctl": len(lineas), "envios_a_la_cola": cod[0x34],
                   "otros": len(lineas) - cod[0x34],
                   "codigos": " ".join(f"{DXG.get(k, hex(k))}:{v}" for k, v in cod.most_common(6))}
            append_csv(run / "ioctl.csv", row)
            print(row, flush=True)


def p_copias(run, a):
    import torch
    n, reps, warm = 8192, 20, 3
    A_h, B_h = torch.randn(n, n), torch.randn(n, n)
    A_p, B_p = A_h.pin_memory(), B_h.pin_memory()
    A, B = A_h.cuda(), B_h.cuda()
    C = torch.mm(A, B)
    out, out_p = torch.empty(n, n).fill_(0), torch.empty(n, n).pin_memory().fill_(0)

    def completa(x, y, destino):
        r = torch.mm(x.to("cuda"), y.to("cuda"))
        return r.to("cpu") if destino is None else destino.copy_(r)

    casos = {"subir una matriz, RAM normal": lambda: A.copy_(A_h),
             "subir una matriz, RAM fijada": lambda: A.copy_(A_p),
             "bajar una matriz, RAM nueva": lambda: C.to("cpu"),
             "bajar una matriz, RAM reutilizada": lambda: out.copy_(C),
             "bajar una matriz, RAM fijada": lambda: out_p.copy_(C),
             "solo multiplicar en la GPU": lambda: torch.mm(A, B),
             "subir + multiplicar + bajar, RAM nueva (punto 4)": lambda: completa(A_h, B_h, None),
             "subir + multiplicar + bajar, RAM reutilizada": lambda: completa(A_h, B_h, out),
             "subir + multiplicar + bajar, RAM fijada": lambda: completa(A_p, B_p, out_p)}
    for nombre, fn in casos.items():
        ts, fallos = [], []
        for i in range(warm + reps):
            torch.cuda.synchronize()
            f0, t0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt, time.perf_counter()
            r = fn()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            f1 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            del r
            if i >= warm:
                ts.append(dt * 1e3)
                fallos.append(f1 - f0)
        d = describe(ts)
        row = {"caso": nombre, "n": n, "mib_por_matriz": n * n * 4 // 2**20, "ms_mediana": round(d["mediana"], 2),
               "ms_q1": round(d["q1"], 2), "ms_q3": round(d["q3"], 2), "reps": reps,
               "fallos_de_pagina_mediana": describe(fallos)["mediana"]}
        append_csv(run / "copias.csv", row)
        print(row, flush=True)


def p_capas(run, a):
    prompts = json.load(open(ROOT / "config" / "prompts_llm.json", encoding="utf-8"))["prompts"]
    for modelo in a.modelo_capas:
        total = oc.n_layers(modelo)
        puntos = sorted({round(total * i / 5) for i in range(6)} | {total - 1})
        for k in puntos:
            o = {"num_predict": 256, "num_ctx": 4096, "seed": 42, "temperature": 0, "num_gpu": k}
            oc.unload(modelo)
            oc.generate(modelo, "Hola", {**o, "num_predict": 8})
            vram = oc.loaded_info(modelo).get("size_vram_mib")
            for rep in range(a.reps):
                for p in prompts:
                    r = oc.generate(modelo, p["texto"], o)
                    append_csv(run / "capas.csv", {"modelo": modelo, "capas_gpu": k, "capas_total": total, "rep": rep,
                                                   "prompt": p["id"], "tok_s_gen": round(r["tok_s_gen"], 3),
                                                   "vram_mib": vram})
            v = [float(r["tok_s_gen"]) for r in csv.DictReader(open(run / "capas.csv"))
                 if r["modelo"] == modelo and int(r["capas_gpu"]) == k]
            print(f"{modelo} {k}/{total} capas: {describe(v)['mediana']:.1f} tokens/s", flush=True)
        oc.unload(modelo)


SIS_RAZONAR = ("Primero razona paso a paso y de forma breve. Después escribe una última línea que empiece con "
               "'RESPUESTA:' seguida solo de la respuesta, en el formato que se pide. Las indicaciones de formato "
               "de la pregunta se aplican únicamente a esa línea.")


def flexible(p7, tarea, texto):
    """Calificador que acepta 'RESPUESTA: 12.', '**12**' o '1.048.576'. Se aplica igual a las dos instrucciones."""
    t = re.split(r"RESPUESTA\W*:", texto, flags=re.I)[-1].replace("**", "").replace("```json", "").replace("```", "")
    t = re.sub(r"^\W*la respuesta( final)? es:?\s*", "", t.strip(), flags=re.I).strip()
    if tarea["tipo"] == "numero":
        t = re.sub(r"\b\d{1,3}(?:[.,\s]\d{3})+\b(?![.,]\d)", lambda m: re.sub(r"[.,\s]", "", m.group(0)), t)
        m = re.search(r"-?\d+(?:[.,]\d+)?", t.splitlines()[0] if t else "")
        t = m.group(0) if m else ""
    return p7.grade(tarea, t.rstrip(". ") if t else "")


def p_razonar(run, a):
    p7 = importlib.import_module("07_local_vs_nube")
    load_env()
    banco = json.load(open(ROOT / "config" / "tareas_eval.json", encoding="utf-8"))
    precios = json.load(open(ROOT / "config" / "precios.json", encoding="utf-8"))
    sal = run / "razonar.csv"
    hechas = {(r["modelo"], r["instruccion"], r["rep"], r["tarea"]) for r in csv.DictReader(open(sal, encoding="utf-8"))} \
        if sal.exists() else set()
    provs = [p7.Ollama(m, oc.HOST) for m in a.modelos] + [p7.Gemini(m) for m in a.nube]
    for prov in provs:
        local, conteo = isinstance(prov, p7.Ollama), {"reintentos": 0}
        prov.warm()
        try:
            for rep in range(a.reps):
                for instr, sis in (("directa", banco["sistema"]), ("razonando", SIS_RAZONAR)):
                    for t in banco["tareas"]:
                        if (prov.model, instr, str(rep), t["id"]) in hechas:
                            continue
                        if not local:
                            time.sleep(4)
                        r = p7.ask_con_reintentos(prov, sis, t["prompt"], 1024, conteo)
                        append_csv(sal, {
                            "modelo": prov.model, "instruccion": instr, "rep": rep, "tarea": t["id"],
                            "categoria": t["categoria"], "acierto_estricto": int(p7.grade(t, r["texto"])),
                            "acierto_flexible": int(flexible(p7, t, r["texto"])),
                            "latencia_s": round(r["latencia_s"], 3), "tokens_entrada": r["tokens_entrada"],
                            "tokens_salida": r["tokens_salida"], "fin": r["fin"],
                            "costo_usd": 0 if local else p7.cost_usd(precios, prov.model, r["tokens_entrada"], r["tokens_salida"]),
                            "respuesta": r["texto"].replace("\n", " | ")})
        except p7.CuotaAgotada as e:
            print(f"[detenido] {prov.name}: {e}. Repetir el comando para continuar.")
        if local:
            oc.unload(prov.model)
        print(f"{prov.name}: terminado, {conteo['reintentos']} reintentos", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pruebas", nargs="+", choices=["ioctl", "copias", "capas", "razonar"])
    ap.add_argument("--out")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modelo-capas", nargs="+", default=["gemma3:4b"])
    ap.add_argument("--modelos", nargs="*", default=["llama3.2:3b", "gemma3:4b", "llama3.1:8b"])
    ap.add_argument("--nube", nargs="*", default=[])
    a = ap.parse_args()
    run = Path(results_dir(a.out))
    write_json(run / "ampliacion_meta.json", {"equipo": host_info(), "args": vars(a), "ollama": oc.version(),
                                              "sistema_razonar": SIS_RAZONAR})
    for p in a.pruebas:
        print(f"\n### {p}", flush=True)
        globals()[f"p_{p}"](run, a)


if __name__ == "__main__":
    main()

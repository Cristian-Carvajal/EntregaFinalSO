"""Demostración del punto 7: la misma pregunta a un modelo local y a uno en la nube.

  python scripts/demo_nube.py                # dos tareas de config/tareas_eval.json
  python scripts/demo_nube.py --tareas ar1   # otras tareas del banco

Si la nube no responde (sin internet o sin cuota), muestra la respuesta guardada de la última
corrida con ese modelo y lo dice en pantalla.
"""
import argparse
import csv
import importlib
import json

from common import RESULTS, ROOT, load_env

p7 = importlib.import_module("07_local_vs_nube")

ap = argparse.ArgumentParser()
ap.add_argument("--local", default="llama3.2:3b")
ap.add_argument("--nube", default="gemini-3.5-flash-lite")
ap.add_argument("--tareas", nargs="+", default=["cl2", "ar1"])
a = ap.parse_args()

load_env()
banco = json.load(open(ROOT / "config" / "tareas_eval.json", encoding="utf-8"))
precios = json.load(open(ROOT / "config" / "precios.json", encoding="utf-8"))
tareas = {t["id"]: t for t in banco["tareas"]}


def guardada(tarea):
    """Primera respuesta de ese modelo en la corrida más reciente que lo tenga."""
    for f in sorted(RESULTS.glob("*/local_vs_nube.csv"), reverse=True):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["proveedor"] == f"gemini:{a.nube}" and r["tarea"] == tarea and not r["error"]:
                return r, f.parent.name
    return None, None


def mostrar(nombre, texto, ok, seg, extra=""):
    marca = "\033[32mcorrecta\033[0m" if ok else "\033[31mincorrecta\033[0m"
    print(f"  {nombre:32s} {' '.join(texto.split())[:40]:14s} {marca}   {seg:.2f} s{extra}")


local = p7.Ollama(a.local, p7.oc.HOST)
print("Cargando el modelo local...", flush=True)
local.warm()
try:
    nube = p7.Gemini(a.nube)
    nube.warm()
except Exception as e:  # noqa: BLE001  sin clave, sin internet o sin cuota
    nube = None
    print(f"La nube no responde ({p7.error_corto(e)}): se muestran respuestas guardadas.")

for tid in a.tareas:
    t = tareas[tid]
    print(f"\nPregunta: {t['prompt']}\nRespuesta esperada: {t['esperado']}")
    r = local.ask(banco["sistema"], t["prompt"], 256)
    mostrar(f"local  {a.local}", r["texto"], p7.grade(t, r["texto"]), r["latencia_s"], "   0 USD")
    try:
        if nube is None:
            raise RuntimeError("sin nube")
        r = nube.ask(banco["sistema"], t["prompt"], 256)
        usd = p7.cost_usd(precios, a.nube, r["tokens_entrada"], r["tokens_salida"])
        mostrar(f"nube   {a.nube}", r["texto"], p7.grade(t, r["texto"]), r["latencia_s"],
                f"   {usd:.6f} USD a precio de lista")
    except Exception as e:  # noqa: BLE001
        g, corrida = guardada(tid)
        if g:
            mostrar(f"nube   {a.nube}", g["respuesta"], g["acierto"] == "1", float(g["latencia_s"]),
                    f"   [guardada, corrida {corrida}]")
        else:
            print(f"  nube   {a.nube}: sin respuesta ({p7.error_corto(e)})")

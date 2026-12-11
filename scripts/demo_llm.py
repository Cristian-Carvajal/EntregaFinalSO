"""Demostración: genera texto mostrando los tokens a medida que salen y al final la velocidad.

  python scripts/demo_llm.py                 # GPU (Ollama decide cuántas capas caben)
  python scripts/demo_llm.py --cpu           # num_gpu=0: todo en CPU
"""
import argparse
import json
import sys
import time

import requests

import ollama_client as oc

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama3.2:3b")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--num-predict", type=int, default=120)
ap.add_argument("--prompt", default="Explica en un párrafo qué hace el kernel de Linux cuando un programa usa la GPU.")
a = ap.parse_args()

opts = {"num_predict": a.num_predict, "temperature": 0, "seed": 42, "num_ctx": 4096}
if a.cpu:
    opts["num_gpu"] = 0
oc.unload(a.model)
print(f"Cargando {a.model} en {'CPU' if a.cpu else 'GPU'}...", flush=True)
body = {"model": a.model, "prompt": a.prompt, "stream": True, "options": opts}
final = {}
with requests.post(f"{oc.HOST}/api/generate", json=body, stream=True, timeout=600) as r:
    for line in r.iter_lines():
        if line:
            msg = json.loads(line)
            sys.stdout.write(msg.get("response", ""))
            sys.stdout.flush()
            if msg.get("done"):
                final = msg
mem = oc.loaded_info(a.model)
tps = final["eval_count"] / final["eval_duration"] * 1e9
print(f"\n\n>>> {tps:.1f} tokens/s | carga {final['load_duration']/1e9:.1f}s | "
      f"memoria del modelo {mem.get('size_mib')} MiB, en VRAM {mem.get('size_vram_mib')} MiB ({mem.get('pct_gpu')}% GPU)")

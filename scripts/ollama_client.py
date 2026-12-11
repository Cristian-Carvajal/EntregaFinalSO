"""Cliente mínimo de la API HTTP de Ollama (https://docs.ollama.com/api).

Las duraciones que devuelve Ollama vienen en nanosegundos. tokens/s de generación
= eval_count / eval_duration · 1e9.
"""
from __future__ import annotations

import json
import os
import time

import requests

HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not HOST.startswith("http"):
    HOST = "http://" + HOST


def version(host=HOST) -> str | None:
    try:
        return requests.get(f"{host}/api/version", timeout=5).json().get("version")
    except requests.RequestException:
        return None


def ps(host=HOST) -> list[dict]:
    """Modelos cargados: size (bytes totales) y size_vram (bytes en la GPU)."""
    return requests.get(f"{host}/api/ps", timeout=10).json().get("models", [])


def show(model, host=HOST) -> dict:
    return requests.post(f"{host}/api/show", json={"model": model}, timeout=30).json()


def n_layers(model, host=HOST) -> int | None:
    """Capas que Ollama puede descargar a la GPU: bloques del transformador + capa de salida."""
    info = show(model, host).get("model_info", {})
    arch = info.get("general.architecture")
    blocks = info.get(f"{arch}.block_count") if arch else None
    return blocks + 1 if blocks else None


def unload(model, host=HOST) -> None:
    """keep_alive=0 descarga el modelo de la memoria (RAM y VRAM)."""
    requests.post(f"{host}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    for _ in range(50):  # esperar a que desaparezca de /api/ps
        if not any(m.get("name") == model or m.get("model") == model for m in ps(host)):
            return
        time.sleep(0.2)


def unload_all(host=HOST) -> list[str]:
    """Descarga todos los modelos cargados; devuelve sus nombres. No falla si no hay servidor."""
    try:
        names = [m.get("name") or m.get("model") for m in ps(host)]
    except requests.RequestException:
        return []
    for n in names:
        unload(n, host)
    return names


def pull(model, host=HOST) -> None:
    r = requests.post(f"{host}/api/pull", json={"model": model, "stream": False}, timeout=None)
    r.raise_for_status()


def generate(model, prompt, options=None, host=HOST, keep_alive="10m", timeout=900) -> dict:
    """Genera en modo streaming para medir en el cliente el tiempo al primer token (TTFT).

    Devuelve las métricas de la respuesta final de Ollama más:
      wall_s, ttft_s, t_ini, t_fin (time.time), texto.
    """
    body = {"model": model, "prompt": prompt, "stream": True, "options": options or {},
            "keep_alive": keep_alive}
    t_ini = time.time()
    t0 = time.perf_counter()
    ttft, parts, final = None, [], {}
    with requests.post(f"{host}/api/generate", json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            if msg.get("response"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(msg["response"])
            if msg.get("done"):
                final = msg
    wall = time.perf_counter() - t0
    ns = 1e9
    ec, ed = final.get("eval_count", 0), final.get("eval_duration", 0)
    pc, pd = final.get("prompt_eval_count", 0), final.get("prompt_eval_duration", 0)
    return {
        "texto": "".join(parts),
        "t_ini": t_ini, "t_fin": time.time(), "wall_s": wall, "ttft_s": ttft,
        "load_s": final.get("load_duration", 0) / ns,
        "total_s": final.get("total_duration", 0) / ns,
        "tokens_prompt": pc, "prompt_s": pd / ns,
        "tokens_gen": ec, "gen_s": ed / ns,
        "tok_s_gen": ec / ed * ns if ed else None,
        "tok_s_prompt": pc / pd * ns if pd else None,
        "done_reason": final.get("done_reason"),
    }


def loaded_info(model, host=HOST) -> dict:
    for m in ps(host):
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            return {"size_mib": size // 2**20, "size_vram_mib": vram // 2**20,
                    "pct_gpu": round(100 * vram / size, 1) if size else None,
                    "context_length": m.get("context_length")}
    return {}

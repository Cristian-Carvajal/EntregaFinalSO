"""E6 · Modelo local (Ollama) contra modelos en la nube (Claude, Gemini) por tipo de tarea.

Responde la recomendación del profesor: ¿para qué tareas conviene un modelo en el PC
y para cuáles uno pagado por tokens? Cada tarea de config/tareas_eval.json tiene una
respuesta verificable, así la calificación es automática y no depende de opinión.

Mide por tarea y por proveedor: acierto, latencia, tokens de entrada y salida, costo en
USD (precios de config/precios.json) y, para el modelo local, energía de la GPU (J).

Proveedores (se omiten los que no tengan credenciales):
  ollama:<modelo>          local, sin credenciales.
  claude:<modelo>          SDK oficial 'anthropic'; credencial ANTHROPIC_API_KEY o 'ant auth login'.
  gemini:<modelo>          SDK oficial 'google-genai'; credencial GEMINI_API_KEY.

Ejemplo:
  python scripts/06_local_vs_nube.py --providers ollama:llama3.2:3b ollama:gemma3:4b \\
         claude:claude-opus-5-5 gemini:gemini-3.8-flash --reps 3

Nota: en las corridas de nube NO se activa el respaldo automático a otro modelo
('fallbacks'), porque mezclaría respuestas de modelos distintos en una misma medición.
Si un proveedor rechaza una tarea, queda registrado como 'rechazo'.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata

import ollama_client as oc
from common import ROOT, append_csv, host_info, results_dir, write_json
from telemetry import Telemetry, load, summarize


# ---------------------------------------------------------------- calificación
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.strip().strip("`'\".").lower())


def _last_line(text: str) -> str:
    lines = [l for l in text.strip().replace("```", "\n").splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _num(x):
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return None


def grade(task: dict, text: str) -> bool:
    t, exp = task["tipo"], task["esperado"]
    if t == "numero":
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", text.replace(" ", ""))
        if not nums:
            return False
        v = _num(nums[-1])
        return v is not None and abs(v - float(exp)) <= task.get("tolerancia", 1e-9)
    if t == "opcion":
        m = re.findall(r"\b([A-D])\b", text)  # mayúsculas: evita la preposición "a"
        return bool(m) and m[0] == exp
    if t == "exacto":
        return _norm(_last_line(text)) == _norm(exp) or _norm(text) == _norm(exp)
    if t == "json":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False
        try:
            got = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False
        if not isinstance(got, dict):
            return False
        got = {_norm(k): v for k, v in got.items()}  # 'artículos' cuenta como 'articulos'
        for k, v in exp.items():
            k = _norm(k)
            if k not in got:
                return False
            if isinstance(v, (int, float)):
                g = _num(got[k])
                if g is None or abs(g - v) > 1e-6:
                    return False
            elif _norm(got[k]) != _norm(v):
                return False
        return True
    raise ValueError(t)


# ---------------------------------------------------------------- proveedores
class Ollama:
    def __init__(self, model, host):
        self.name, self.model, self.host = f"ollama:{model}", model, host

    def warm(self):
        """Carga el modelo antes de medir, para que la latencia no incluya leerlo del disco."""
        oc.generate(self.model, "Hola", {"num_predict": 4, "num_ctx": 4096}, self.host)

    def ask(self, system, prompt, max_tokens):
        r = oc.generate(self.model, f"{system}\n\n{prompt}",
                        {"num_predict": max_tokens, "temperature": 0, "seed": 42, "num_ctx": 4096}, self.host)
        return {"texto": r["texto"], "tokens_entrada": r["tokens_prompt"], "tokens_salida": r["tokens_gen"],
                "tokens_razonamiento": 0, "t_ini": r["t_ini"], "t_fin": r["t_fin"], "latencia_s": r["wall_s"],
                "fin": r.get("done_reason")}


class Claude:
    def __init__(self, model, effort):
        import anthropic  # SDK oficial
        self.client = anthropic.Anthropic()
        self.name, self.model, self.effort = f"claude:{model}", model, effort

    def ask(self, system, prompt, max_tokens):
        t_ini, t0 = time.time(), time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,  # margen para el razonamiento adaptativo; la respuesta pedida es corta
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort},
        )
        lat = time.perf_counter() - t0
        text = "".join(b.text for b in resp.content if b.type == "text")
        return {"texto": text, "tokens_entrada": resp.usage.input_tokens,
                # output_tokens incluye los tokens de razonamiento, que se cobran como salida
                "tokens_salida": resp.usage.output_tokens, "tokens_razonamiento": None,
                "t_ini": t_ini, "t_fin": time.time(), "latencia_s": lat,
                "fin": "rechazo" if resp.stop_reason == "refusal" else resp.stop_reason}


class Gemini:
    def __init__(self, model):
        from google import genai  # SDK oficial 'google-genai'
        from google.genai import types
        self.client, self.types = genai.Client(), types
        self.name, self.model = f"gemini:{model}", model

    def ask(self, system, prompt, max_tokens):
        t_ini, t0 = time.time(), time.perf_counter()
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=self.types.GenerateContentConfig(system_instruction=system, temperature=0))
        lat = time.perf_counter() - t0
        um = resp.usage_metadata
        thoughts = getattr(um, "thoughts_token_count", 0) or 0
        return {"texto": resp.text or "", "tokens_entrada": um.prompt_token_count,
                # los tokens de razonamiento se cobran como salida
                "tokens_salida": (um.candidates_token_count or 0) + thoughts, "tokens_razonamiento": thoughts,
                "t_ini": t_ini, "t_fin": time.time(), "latencia_s": lat,
                "fin": str(resp.candidates[0].finish_reason) if resp.candidates else None}


def build(spec, a):
    kind, _, model = spec.partition(":")
    try:
        if kind == "ollama":
            return Ollama(model, a.host)
        if kind == "claude":
            return Claude(model, a.claude_effort)
        if kind == "gemini":
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise RuntimeError("falta GEMINI_API_KEY")
            return Gemini(model)
    except Exception as e:  # noqa: BLE001
        print(f"[omitido] {spec}: {e}")
        return None
    raise SystemExit(f"Proveedor desconocido: {spec}")


def cost_usd(prices, model, tin, tout):
    p = prices.get("nube", {}).get(model)
    if not p:
        return None
    return round((tin * p["entrada_usd_mtok"] + tout * p["salida_usd_mtok"]) / 1e6, 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--host", default=oc.HOST)
    ap.add_argument("--providers", nargs="+", default=["ollama:llama3.2:3b"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256, help="tope de salida del modelo local")
    ap.add_argument("--claude-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--tareas", default=str(ROOT / "config" / "tareas_eval.json"))
    a = ap.parse_args()

    bank = json.load(open(a.tareas, encoding="utf-8"))
    prices = json.load(open(ROOT / "config" / "precios.json", encoding="utf-8"))
    run = results_dir(a.out)
    out = run / "local_vs_nube.csv"
    tel = run / "local_vs_nube_telemetria.csv"
    write_json(run / "local_vs_nube_meta.json", {"equipo": host_info(), "args": vars(a), "precios": prices})

    providers = [p for p in (build(s, a) for s in a.providers) if p]
    with Telemetry(tel, 0.2):
        for prov in providers:
            if hasattr(prov, "warm"):
                prov.warm()
            abort = False
            for rep in range(a.reps):
                if abort:
                    break
                for i, task in enumerate(bank["tareas"]):
                    try:
                        r = prov.ask(bank["sistema"], task["prompt"], a.max_tokens)
                        ok = grade(task, r["texto"])
                        err = None
                    except Exception as e:  # noqa: BLE001
                        r, ok, err = {"t_ini": time.time(), "t_fin": time.time()}, False, str(e)[:200]
                        if rep == 0 and i == 0:  # sin credenciales o sin servicio: no seguir con este proveedor
                            print(f"[omitido] {prov.name}: la primera petición falló: {err}")
                            abort = True
                    model = prov.name.split(":", 1)[1]
                    row = {"proveedor": prov.name, "rep": rep, "tarea": task["id"], "categoria": task["categoria"],
                           "acierto": int(ok), "latencia_s": round(r.get("latencia_s") or 0, 3),
                           "tokens_entrada": r.get("tokens_entrada"), "tokens_salida": r.get("tokens_salida"),
                           "tokens_razonamiento": r.get("tokens_razonamiento"), "fin": r.get("fin"),
                           "costo_usd": cost_usd(prices, model, r.get("tokens_entrada") or 0,
                                                 r.get("tokens_salida") or 0) if not prov.name.startswith("ollama") else 0.0,
                           "respuesta": (r.get("texto") or "")[:300].replace("\n", " | "), "error": err,
                           "t_ini": r["t_ini"], "t_fin": r["t_fin"]}
                    append_csv(out, row)
                    if abort:
                        break
                    print(f"{prov.name:28s} {task['id']} rep{rep}: {'OK ' if ok else 'MAL'} "
                          f"{row['latencia_s']:6.2f}s  {row['respuesta'][:50]!r}")

    # energía de la GPU local por petición
    import csv
    trows = load(tel)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    for r in rows:
        s = summarize(tel, float(r["t_ini"]), float(r["t_fin"]), trows) if r["proveedor"].startswith("ollama") else {}
        r["gpu_energia_j"] = s.get("gpu_energia_j")
    with open(run / "local_vs_nube_con_energia.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

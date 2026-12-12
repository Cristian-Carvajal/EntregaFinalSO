"""Punto 7 · Recomendaciones del profesor: modelo local (Ollama) contra la nube (Claude, Gemini).

Responde dos preguntas: ¿qué herramienta resuelve mejor cada tipo de tarea?, y ¿conviene
tener la IA en el PC en vez de pagar tokens? Cada tarea de config/tareas_eval.json tiene una
respuesta verificable, así la calificación es automática y no depende de opinión.

Mide por tarea y por proveedor: acierto, latencia, tokens de entrada y salida, costo en
USD (precios de config/precios.json) y, para el modelo local, energía de la GPU (J).

Proveedores (se omiten los que no tengan credenciales):
  ollama:<modelo>          local, sin credenciales.
  claude:<modelo>          SDK oficial 'anthropic'; credencial ANTHROPIC_API_KEY o 'ant auth login'.
  gemini:<modelo>          SDK oficial 'google-genai'; credencial GEMINI_API_KEY.

Ejemplo:
  python scripts/07_local_vs_nube.py --providers ollama:llama3.2:3b ollama:gemma3:4b \\
         gemini:gemini-3.5-flash-lite --reps 3

Agregar la nube a una corrida que ya tiene los modelos locales (no repite ni borra lo medido):
  python scripts/07_local_vs_nube.py --providers gemini:gemini-3.5-flash-lite --out results/<corrida>

Credenciales: variables de entorno o archivo .env en la raíz (ver .env.example).

Notas:
- En las corridas de nube NO se activa el respaldo automático a otro modelo ('fallbacks'),
  porque mezclaría respuestas de modelos distintos en una misma medición. Si un proveedor
  rechaza una tarea, queda registrado como 'rechazo'.
- El modelo local corre con temperatura 0 y semilla fija; aun así su texto puede variar un poco. La nube corre con sus valores
  por defecto: la API de Claude, en la versión 2026-10-21, da error 400 si se envía 'temperature',
  Gemini 3.6+ la ignora y para los Gemini 3 anteriores Google recomienda no cambiarla. Por eso en la
  nube las 3 repeticiones pueden dar respuestas distintas.
- Límite de peticiones de la nube: el script espera --pausa-nube segundos entre peticiones y reintenta
  los errores 429 y 5xx. La latencia es solo la de la petición que respondió. Si la cuota se agota, se
  detiene; al repetir el mismo comando continúa donde quedó.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import time
import unicodedata
from datetime import datetime

import ollama_client as oc
from common import ROOT, append_csv, host_info, load_env, results_dir, write_json
from telemetry import Telemetry, energia_gpu_j, load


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
        self.client = anthropic.Anthropic(max_retries=0)  # reintenta ask_con_reintentos, fuera de la latencia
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
        self.version = None

    def warm(self):
        """Comprueba la clave y el modelo, y abre la conexión antes de medir. No genera tokens."""
        self.version = self.client.models.get(model=self.model).version

    def ask(self, system, prompt, max_tokens):
        t_ini, t0 = time.time(), time.perf_counter()
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            # sin 'temperature' ni nivel de razonamiento: valores por defecto del modelo.
            # max_output_tokens acota el costo; incluye los tokens de razonamiento.
            config=self.types.GenerateContentConfig(system_instruction=system, max_output_tokens=8192))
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


class CuotaAgotada(Exception):
    """El proveedor sigue rechazando peticiones después de los reintentos."""


def _codigo(e):
    return getattr(e, "code", None) or getattr(e, "status_code", None)


def error_corto(e) -> str:
    """Código y tipo del error. El mensaje completo puede traer datos del proyecto del usuario."""
    return f"{_codigo(e) or ''} {getattr(e, 'status', None) or type(e).__name__}".strip()


def ask_con_reintentos(prov, system, prompt, max_tokens, conteo):
    """Reintenta 429 y 5xx. Cada intento mide su propia latencia, así que la espera no cuenta."""
    esperas = [15, 30, 60, 60]
    for n in range(len(esperas) + 1):
        try:
            return prov.ask(system, prompt, max_tokens)
        except Exception as e:  # noqa: BLE001
            if _codigo(e) not in (429, 500, 502, 503, 504, 529):
                raise
            if n == len(esperas) or "PerDay" in str(e):  # la cuota diaria no se recupera esperando
                raise CuotaAgotada(error_corto(e)) from e
            m = re.search(r"retryDelay'?\"?: '?\"?(\d+)", str(e))  # espera que sugiere Google, si viene
            s = max(esperas[n], int(m.group(1)) + 1 if m else 0)
            conteo["reintentos"] += 1
            print(f"  {prov.name}: {error_corto(e)}; reintento en {s} s")
            time.sleep(s)


def cost_usd(prices, model, tin, tout):
    p = prices.get("nube", {}).get(model)
    if not p:
        return None
    return round((tin * p["entrada_usd_mtok"] + tout * p["salida_usd_mtok"]) / 1e6, 6)


def medir(prov, a, bank, prices, out, hechas, conteo):
    """Pide todas las tareas pendientes a un proveedor y agrega una fila por tarea al CSV."""
    local = isinstance(prov, Ollama)
    model = prov.name.split(":", 1)[1]
    primera = True
    for rep in range(a.reps):
        for task in bank["tareas"]:
            if (prov.name, rep, task["id"]) in hechas:
                continue
            if not local and not primera:
                time.sleep(a.pausa_nube)
            try:
                r = ask_con_reintentos(prov, bank["sistema"], task["prompt"], a.max_tokens, conteo)
                ok, err = grade(task, r["texto"]), None
            except CuotaAgotada:
                raise
            except Exception as e:  # noqa: BLE001
                if primera:  # sin credenciales o sin servicio: no seguir con este proveedor
                    raise
                r, ok, err = {"t_ini": time.time(), "t_fin": time.time()}, False, error_corto(e)
                conteo["errores"] += 1
            primera = False
            row = {"proveedor": prov.name, "rep": rep, "tarea": task["id"], "categoria": task["categoria"],
                   "acierto": int(ok), "latencia_s": round(r.get("latencia_s") or 0, 3),
                   "tokens_entrada": r.get("tokens_entrada"), "tokens_salida": r.get("tokens_salida"),
                   "tokens_razonamiento": r.get("tokens_razonamiento"), "fin": r.get("fin"),
                   "costo_usd": 0.0 if local else cost_usd(prices, model, r.get("tokens_entrada") or 0,
                                                           r.get("tokens_salida") or 0),
                   "respuesta": (r.get("texto") or "")[:300].replace("\n", " | "), "error": err,
                   "t_ini": r["t_ini"], "t_fin": r["t_fin"]}
            append_csv(out, row)
            print(f"{prov.name:28s} {task['id']} rep{rep}: {'OK ' if ok else 'MAL'} "
                  f"{row['latencia_s']:6.2f}s  {row['respuesta'][:50]!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--host", default=oc.HOST)
    ap.add_argument("--providers", nargs="+", default=["ollama:llama3.2:3b"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256, help="tope de salida del modelo local")
    ap.add_argument("--pausa-nube", type=float, default=4.0, help="segundos entre peticiones a la nube")
    ap.add_argument("--claude-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--tareas", default=str(ROOT / "config" / "tareas_eval.json"))
    a = ap.parse_args()

    loaded = load_env()
    if loaded:
        print("Variables cargadas de .env:", ", ".join(loaded))  # solo nombres, nunca valores
    bank = json.load(open(a.tareas, encoding="utf-8"))
    prices = json.load(open(ROOT / "config" / "precios.json", encoding="utf-8"))
    run = results_dir(a.out)
    out = run / "local_vs_nube.csv"
    tel = run / "local_vs_nube_telemetria.csv"
    meta_path = run / "local_vs_nube_meta.json"

    # (proveedor, rep, tarea) ya medidos en esta carpeta: no se repiten
    hechas = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            hechas = {(r["proveedor"], int(r["rep"]), r["tarea"]) for r in csv.DictReader(f)}

    providers = []
    for p in (build(s, a) for s in a.providers):
        if p is None:
            continue
        if all((p.name, rep, t["id"]) in hechas for rep in range(a.reps) for t in bank["tareas"]):
            print(f"[omitido] {p.name}: ya tiene todas las tareas en {out}")
            continue
        providers.append(p)
    hay_local = any(isinstance(p, Ollama) for p in providers)
    if hay_local and tel.exists():
        raise SystemExit(f"{tel} ya existe y medir otro modelo local la sobrescribiría: usa otra carpeta en --out.")

    meta = {"equipo": host_info(), "args": vars(a), "precios": prices, "proveedores": {}}
    previa = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else None

    # la telemetría mide la GPU de este equipo: solo hace falta si corre un modelo local
    with Telemetry(tel, 0.2) if hay_local else contextlib.nullcontext():
        for prov in providers:
            conteo = {"inicio": datetime.now().isoformat(timespec="seconds"), "reintentos": 0, "errores": 0}
            try:
                if hasattr(prov, "warm"):
                    prov.warm()
                conteo["version_modelo"] = getattr(prov, "version", None)
                medir(prov, a, bank, prices, out, hechas, conteo)
            except CuotaAgotada as e:
                conteo["detenido"] = str(e)
                print(f"[detenido] {prov.name}: {e}. Lo medido quedó guardado; repite el comando para continuar.")
            except Exception as e:  # noqa: BLE001  credenciales, modelo inexistente o servicio caído
                conteo["detenido"] = error_corto(e)
                print(f"[omitido] {prov.name}: {error_corto(e)}")
            conteo["fin"] = datetime.now().isoformat(timespec="seconds")
            meta["proveedores"][prov.name] = conteo
    if providers:
        if previa:  # se conserva la ficha de la medición anterior
            previa.setdefault("agregados", []).append(meta)
        write_json(meta_path, previa or meta)

    if not out.exists():
        print("Ningún proveedor respondió; no hay resultados.")
        return

    # energía de la GPU local por petición
    trows = load(tel) if tel.exists() else []
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    for r in rows:
        r["gpu_energia_j"] = (energia_gpu_j(trows, float(r["t_ini"]), float(r["t_fin"]))
                              if r["proveedor"].startswith("ollama") else None)
    with open(run / "local_vs_nube_con_energia.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Resultados en {run}")


if __name__ == "__main__":
    main()

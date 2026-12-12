"""Utilidades compartidas por los scripts de experimentos.

- Carpeta de resultados por equipo y fecha: results/<host>_<AAAAMMDD-HHMMSS>/
- Registro de fases (marcas de tiempo) para cruzar cada fase con la telemetría.
- Estadística descriptiva sin dependencias externas (mediana, IQR, media, desviación).
"""
from __future__ import annotations

import csv
import json
import os
import platform
import socket
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_env(path: Path = ROOT / ".env") -> list[str]:
    """Carga líneas NOMBRE=VALOR de .env en el entorno, sin pisar variables ya definidas.

    Sirve para las credenciales del punto 7 (ANTHROPIC_API_KEY, GEMINI_API_KEY). Ignora líneas vacías,
    comentarios y valores vacíos. Devuelve solo los nombres cargados, nunca los valores.
    """
    if not path.exists():
        return []
    loaded = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


def results_dir(explicit: str | None = None) -> Path:
    """Devuelve la carpeta de resultados de la corrida actual.

    Prioridad: argumento explícito > variable RUN_DIR (la fija run_all.sh) > carpeta nueva.
    """
    if explicit:
        d = Path(explicit)
    elif os.environ.get("RUN_DIR"):
        d = Path(os.environ["RUN_DIR"])
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        d = RESULTS / f"{socket.gethostname()}_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def append_csv(path: Path, row: dict) -> None:
    """Agrega una fila a un CSV; escribe el encabezado si el archivo no existe."""
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


class Phases:
    """Registra fases con marcas de tiempo (time.time) en <run>/<name>_phases.jsonl."""

    def __init__(self, run_dir: Path, name: str):
        self.path = run_dir / f"{name}_phases.jsonl"

    def mark(self, label: str, t0: float, t1: float, **extra) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"fase": label, "t0": t0, "t1": t1, **extra}, ensure_ascii=False) + "\n")


def describe(values: list[float]) -> dict:
    """Estadística descriptiva robusta para n repeticiones."""
    v = sorted(float(x) for x in values)
    n = len(v)
    if n == 0:
        return {"n": 0}
    q = statistics.quantiles(v, n=4, method="inclusive") if n >= 2 else [v[0], v[0], v[0]]
    return {
        "n": n,
        "mediana": statistics.median(v),
        "q1": q[0],
        "q3": q[2],
        "iqr": q[2] - q[0],
        "media": statistics.fmean(v),
        "desv": statistics.stdev(v) if n >= 2 else 0.0,
        "min": v[0],
        "max": v[-1],
    }


def sh(cmd: str, timeout: int = 30) -> str:
    """Ejecuta un comando de shell y devuelve stdout+stderr (no lanza excepción)."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def host_info() -> dict:
    """Datos mínimos del equipo para acompañar cada archivo de resultados."""
    info = {
        "host": socket.gethostname(),
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "wsl": "microsoft" in platform.release().lower(),
    }
    try:
        info["os"] = dict(
            line.strip().split("=", 1) for line in open("/etc/os-release") if "=" in line
        ).get("PRETTY_NAME", "").strip('"')
    except OSError:
        pass
    info["cpu"] = sh("lscpu | grep -m1 'Model name' | cut -d: -f2").strip()
    info["gpu"] = sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    info["energia_ac"] = sh("cat /sys/class/power_supply/A*/online 2>/dev/null | head -1") or "desconocido"
    info["perfil_energia"] = sh("powerprofilesctl get 2>/dev/null") or "desconocido"
    return info


def now() -> float:
    return time.time()

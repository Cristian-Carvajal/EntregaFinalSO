"""Energía de la CPU y la GPU por fase, a partir de un registro de HWiNFO64 (Windows).

En WSL2 no se puede leer la potencia ni la temperatura de la CPU. HWiNFO64 las registra desde
Windows; este script cruza su CSV con las horas de inicio y fin de cada medición.

1) Filtrar el registro (deja solo CPU y GPU; el original trae datos de todo el equipo):
     python scripts/energia_hwinfo.py filtrar Registro.CSV results/<carpeta>/hwinfo.csv
2) Calcular (matmul.csv, ollama.csv y local_vs_nube.csv de las corridas indicadas):
     python scripts/energia_hwinfo.py calcular results/<carpeta>/hwinfo.csv results/<corrida> [...]

Energía = potencia media de las muestras de la fase × duración. Se omiten las fases con menos
de 4 muestras. La hora del registro es la local del equipo: se calcula en la misma zona horaria.
"""
import csv
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

# nombre propio: texto con el que empieza la columna en HWiNFO en español
COLS = {"cpu_w": "Potencia total de CPU [W]", "cpu_temp_c": "CPU (Tctl/Tdie)", "cpu_mhz": "Core 0 Reloj (",
        "gpu_w": "GPU Potencia [W]", "gpu_temp_c": "Temperatura de la GPU"}


def filtrar(src, dst):
    rows = list(csv.reader(open(src, encoding="latin-1")))
    # los encabezados vienen en UTF-8; las unidades, en latin-1
    head = [h.encode("latin-1").decode("utf-8", "replace") for h in rows[0]]
    idx = {k: next(i for i, h in enumerate(head) if h.startswith(v)) for k, v in COLS.items()}
    n = 0
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", *COLS])
        for r in rows[1:]:
            try:
                t = datetime.strptime(f"{r[0]} {r[1]}", "%d.%m.%Y %H:%M:%S.%f").timestamp()
                w.writerow([round(t, 3), *(float(r[i]) for i in idx.values())])
                n += 1
            except (ValueError, IndexError):  # pie del registro
                continue
    print(f"{n} muestras en {dst}")


def ventana(hw, spans):
    """Muestras dentro de los intervalos, sin el primer segundo: el sensor promedia hacia atrás."""
    return [r for r in hw if any(a + 1 <= r["t"] <= b for a, b in spans)]


def calcular(hwcsv, runs):
    hw = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(hwcsv, encoding="utf-8"))]
    fases = []  # (fase, unidad, intervalos, segundos por unidad)
    leer = lambda p: list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []
    for run in map(Path, runs):
        for r in leer(run / "matmul.csv"):
            fases.append((f"{r['caso']} N={r['n']}", "multiplicación", [(float(r["t_ini"]), float(r["t_fin"]))],
                          float(r["t_mediana_ms"]) / 1e3))
        g = {}
        for r in leer(run / "ollama.csv"):
            g.setdefault(f"{r['modelo']} en {r['modo'].upper()}", []).append(r)
        for k, v in g.items():
            fases.append((k, "token", [(float(r["t_ini"]), float(r["t_fin"])) for r in v],
                          sum(float(r["wall_s"]) for r in v) / sum(int(r["tokens_gen"]) for r in v)))
    print("| Fase | Muestras | CPU (W) | GPU (W) | CPU (°C máx.) | CPU (MHz) | Unidad | J CPU | J GPU | J CPU+GPU |")
    print("|:--|--:|--:|--:|--:|--:|:--|--:|--:|--:|")
    for nombre, unidad, spans, seg in fases:
        # peticiones seguidas cuentan como un solo intervalo
        ini, fin = min(a for a, _ in spans), max(b for _, b in spans)
        if ini < hw[0]["t"] or fin > hw[-1]["t"]:
            continue  # la fase no quedó completa en el registro
        m = ventana(hw, [(ini, fin)])
        if len(m) < 4:
            continue
        c, g = st.mean(r["cpu_w"] for r in m), st.mean(r["gpu_w"] for r in m)
        print(f"| {nombre} | {len(m)} | {c:.1f} | {g:.1f} | {max(r['cpu_temp_c'] for r in m):.0f} | "
              f"{st.median(r['cpu_mhz'] for r in m):.0f} | {unidad} | {c*seg:.2f} | {g*seg:.2f} | {(c+g)*seg:.2f} |")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "filtrar":
        filtrar(*sys.argv[2:])
    elif len(sys.argv) >= 4 and sys.argv[1] == "calcular":
        calcular(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)

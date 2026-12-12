"""Análisis: tablas (Markdown) y figuras (PNG) a partir de los datos crudos de una corrida.

Uso:
  python scripts/analizar.py results/<corrida>                       # una corrida
  python scripts/analizar.py results/<A> results/<B> --comparar results/comparacion

Escribe <corrida>/RESUMEN.md y <corrida>/figuras/*.png, ordenados por los puntos de la
propuesta. Con --comparar, une corridas de equipos distintos (Fedora y WSL2) en tablas
lado a lado. Todo sale de los CSV y JSON de la corrida: no hay números escritos a mano.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import ROOT  # noqa: E402

# Paleta categórica validada (orden fijo; el color sigue a la entidad, no al rango)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
COLOR_CASO = {"gpu-fp32": C[0], "cpu-fp32": C[1], "gpu-fp16": C[2], "gpu-fp32+copia": C[3], "gpu-tf32": C[4],
              "gpu": C[0], "cpu": C[1]}
ORDEN_CASOS = ["cpu-fp32", "gpu-fp32", "gpu-fp32+copia", "gpu-tf32", "gpu-fp16"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "text.color": TXT,
})


def md_table(df: pd.DataFrame, floatfmt=".2f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_sin datos_"


def save(fig, path: Path) -> str:
    fig.savefig(path)
    plt.close(fig)
    return path.name


def log_ticks(ax, values):
    """Marcas solo en los valores medidos; sin etiquetas menores superpuestas."""
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(values, [str(int(v)) for v in values])


def cmd_output(text: str, cmd: str, max_lines: int = 3) -> str:
    """Salida del comando '$ cmd' en un archivo de inventario (hasta la siguiente orden o sección)."""
    lines, out, on = text.splitlines(), [], False
    for ln in lines:
        if ln.startswith("$ "):
            if on:
                break
            on = ln[2:].startswith(cmd)
            continue
        if ln.startswith("====="):
            if on:
                break
            continue
        if on and ln.strip():
            out.append(ln.strip())
    return " · ".join(out[:max_lines]) if out else "—"


def telemetry_fig(tel: Path, path: Path, title: str, phases: Path | None = None, marks: list | None = None,
                  horizontal: bool = False) -> str:
    """Paneles apilados con eje x común: cada medida en su propio eje (sin ejes dobles)."""
    t = pd.read_csv(tel)
    t0 = t.t.iloc[0]
    t["s"] = t.t - t0
    panels = [("gpu_w", "potencia GPU (W)", C[0]), ("sm_mhz", "reloj SM (MHz)", C[0]),
              ("gpu_temp_c", "temperatura GPU (°C)", C[0]), ("vram_mib", "VRAM usada (MiB)", C[0]),
              ("cpu_util", "uso de CPU (%)", C[1]), ("cpu_mhz", "reloj CPU (MHz)", C[1]),
              ("cpu_temp_c", "temperatura CPU (°C)", C[1])]
    panels = [p for p in panels if p[0] in t and t[p[0]].notna().any() and t[p[0]].nunique() > 1]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 1.2 * len(panels) + 0.6), sharex=True, squeeze=False)
    axes = axes[:, 0]
    if marks is None:
        marks = [json.loads(l) for l in open(phases)] if phases and phases.exists() else []
    span, kept = t.s.iloc[-1] or 1, []
    for m in marks:   # una marca a menos del 4 % del ancho de la anterior se une a ella
        if not kept or (m["t0"] - kept[-1]["t0"]) / span > 0.04:
            kept.append(dict(m))
        else:
            kept[-1]["fase"] += " + " + m["fase"]
            kept[-1]["t1"] = m["t1"]
    marks = kept
    for ax, (col, lab, color) in zip(axes, panels):
        ax.plot(t.s, t[col], color=color, linewidth=1.2)
        ax.set_ylabel(lab, fontsize=7)
        for m in marks:   # inicio de cada fase: línea vertical, etiqueta girada para que no se monten
            ax.axvline(m["t0"] - t0, color=TXT2, linewidth=0.8, linestyle="--")
    anchas = marks and (horizontal or all((m["t1"] - m["t0"]) / span > 0.08 for m in marks))
    for m in marks:
        if anchas:   # fases largas: etiqueta horizontal sobre el primer panel, centrada en la fase
            axes[0].annotate(m["fase"], ((m["t0"] + m["t1"]) / 2 - t0, 1.02), xycoords=("data", "axes fraction"),
                             ha="center", va="bottom", fontsize=7, color=TXT2)
        else:        # fases cortas: etiqueta girada junto a la línea de inicio
            axes[0].annotate(m["fase"], (m["t0"] - t0, 1.0), xycoords=("data", "axes fraction"), rotation=90,
                             ha="right", va="top", fontsize=7, color=TXT2, xytext=(-2, -2), textcoords="offset points")
    axes[0].set_title(title, pad=16 if anchas else 6)
    axes[-1].set_xlabel("segundos desde el inicio")
    return save(fig, path)


MOTIVOS_RELOJ = {0x1: "inactiva", 0x4: "lim_potencia_sw", 0x8: "freno_hw",
                 0x20: "termico_sw", 0x40: "termico_hw", 0x80: "freno_potencia_hw"}


def tabla_motivos_reloj(run: Path, nombre: str):
    """% de muestras de cada fase con cada motivo de reducción de reloj (bits de NVML)."""
    ph, tel = run / f"{nombre}_phases.jsonl", run / f"{nombre}_telemetria.csv"
    if not (ph.exists() and tel.exists()):
        return None
    t = pd.read_csv(tel)
    if "clk_reasons" not in t or t.clk_reasons.isna().all():
        return None
    filas = []
    for line in open(ph):
        p = json.loads(line)
        w = t[(t.t >= p["t0"]) & (t.t <= p["t1"])].dropna(subset=["clk_reasons"])
        if len(w) < 3:
            continue
        bits = w.clk_reasons.astype(int)
        fila = {"fase": p["fase"], "muestras": len(w), "gpu_util_mediana": w.gpu_util.median(),
                "sm_mhz_mediana": w.sm_mhz.median(), "gpu_w_mediana": w.gpu_w.median(),
                "gpu_temp_max": w.gpu_temp_c.max()}
        for b, nom in MOTIVOS_RELOJ.items():
            fila[f"pct_{nom}"] = 100 * ((bits & b) > 0).mean()
        filas.append(fila)
    df = pd.DataFrame(filas)
    return df[[c for c in df.columns if not c.startswith("pct_") or df[c].any()]] if len(df) else df


# ---------------------------------------------------------------- puntos de la propuesta
def p1_gpu(run, figs, out):
    p = run / "gpu.json"
    if not p.exists():
        return
    d = json.load(open(p))
    nv, cu, eq, rp = d.get("nvml", {}), d.get("cuda", {}), d.get("equipo", {}), d.get("reposo", {})
    rows = [("Equipo", eq.get("host")), ("SO / kernel", f"{eq.get('os')} / {eq.get('kernel')}"),
            ("WSL2", eq.get("wsl")), ("CPU", eq.get("cpu")), ("GPU", nv.get("nombre")),
            ("Driver", nv.get("driver")), ("CUDA (driver / runtime)", f"{nv.get('cuda_driver')} / {cu.get('cuda_runtime')}"),
            ("VRAM total (MiB)", nv.get("vram_total_mib")), ("Capacidad de cómputo", cu.get("capacidad_computo")),
            ("Multiprocesadores (SM)", cu.get("multiprocesadores_sm")), ("Reloj SM máximo (MHz)", nv.get("sm_mhz_max")),
            ("Límite de potencia (W)", nv.get("limite_potencia_w")),
            ("PCIe actual", f"Gen{nv.get('pcie_gen_actual')} x{nv.get('pcie_ancho_actual')}"),
            (f"Reposo ({rp.get('segundos')} s): estado P", f"{rp.get('pstate_mas_frecuente')} (vistos: {', '.join(rp.get('pstates_vistos', []))})"),
            ("Reposo: potencia mediana (W)", rp.get("potencia_w_mediana")),
            ("Reposo: reloj SM mediano (MHz)", rp.get("sm_mhz_mediana")),
            ("Reposo: temperatura mediana (°C)", rp.get("temp_c_mediana")),
            ("Reposo: VRAM usada (MiB)", rp.get("vram_usada_mib_mediana"))]
    out.append("## Punto 1 · La GPU y sus características\n")
    out.append(md_table(pd.DataFrame(rows, columns=["Dato", "Valor"])))


def p2_driver(run, figs, out):
    p = run / "driver.txt"
    if not p.exists():
        return
    txt = open(p, encoding="utf-8", errors="replace").read()
    rows = [("WSL2", cmd_output(txt, "grep -qi microsoft")),
            ("Módulos cargados (lsmod)", cmd_output(txt, "lsmod", 4)),
            ("Versión del módulo", cmd_output(txt, "modinfo -F version")),
            ("Licencia del módulo", cmd_output(txt, "modinfo -F license")),
            ("Firma del módulo", cmd_output(txt, "modinfo nvidia 2>/dev/null | grep")),
            ("Secure Boot", cmd_output(txt, "mokutil --sb-state")),
            ("Paquetes (rpm)", cmd_output(txt, "rpm -qa", 6)),
            ("Driver de usuario", cmd_output(txt, "ldconfig -p", 3)),
            ("Archivos de dispositivo", cmd_output(txt, "ls -l /dev/nvidia*", 6))]
    out.append("\n## Punto 2 · El driver\n")
    out.append(md_table(pd.DataFrame(rows, columns=["Dato", "Valor"])))
    s = run / "strace_capas.txt"
    if s.exists():
        out.append("\n### Capas: llamadas al sistema de un programa que usa la GPU (strace)\n")
        out.append("```\n" + open(s, encoding="utf-8").read().strip() + "\n```")


def p3_vram(run, figs, out):
    p = run / "vram.json"
    if not p.exists():
        return
    d = json.load(open(p))
    keys = [("gpu", "GPU"), ("vram_total_cuda_mib", "VRAM total según CUDA (MiB)"),
            ("vram_libre_cuda_mib", "VRAM libre según CUDA (MiB)"), ("vram_usada_antes_mib", "VRAM usada antes (MiB)"),
            ("vram_usada_con_contexto_mib", "con el contexto CUDA (MiB)"), ("contexto_cuda_mib", "costo del contexto CUDA (MiB)"),
            ("gib_pedidos", "GiB pedidos"), ("t_reserva_s", "tiempo de reservar y escribir (s)"),
            ("vram_usada_reservado_mib", "VRAM usada con la reserva (MiB)"),
            ("incremento_por_reserva_mib", "incremento por la reserva (MiB)"),
            ("vram_usada_liberado_mib", "VRAM usada tras liberar (MiB)")]
    rows = [(lab, d.get(k)) for k, lab in keys]
    pr = d.get("proceso_con_reserva", {})
    rows.append(("¿El driver lista el proceso con la reserva?",
                 "lista no disponible" if not pr.get("lista_disponible") else
                 ("sí" if pr.get("este_proceso_listado") else "no")
                 + (f" ({pr['vram_de_este_proceso_mib']} MiB)" if pr.get("vram_de_este_proceso_mib") is not None
                    else ", sin dato de MiB por proceso")))
    out.append("\n## Punto 3 · Acceso a CUDA y VRAM\n")
    out.append(md_table(pd.DataFrame(rows, columns=["Dato", "Valor"])))
    tel = run / "vram_telemetria.csv"
    if tel.exists():
        ph = run / "vram_phases.jsonl"   # 'mantener' es el intervalo entre la reserva y 'liberar'
        fases = [json.loads(l) for l in open(ph)] if ph.exists() else []
        figs.append(telemetry_fig(tel, run / "figuras" / "p3_vram.png",
                                  f"VRAM, reloj y potencia al reservar {d.get('gib_pedidos')} GiB",
                                  marks=[f for f in fases if f["fase"] != "mantener"]))
        out.append(f"\n![VRAM](figuras/{figs[-1]})")


def p4_matmul(run, figs, out):
    p = run / "matmul_con_telemetria.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    casos = [c for c in ORDEN_CASOS if c in set(df.caso)]
    for i, case in enumerate(casos):
        s = df[df.caso == case]
        ax.plot(s.n, s.t_mediana_ms, color=COLOR_CASO.get(case, C[i]), marker=MARK[ORDEN_CASOS.index(case)], label=case)
    ax.set(xscale="log", yscale="log", xlabel="tamaño de la matriz N (N×N)", ylabel="ms por multiplicación (mediana)",
           title="Tiempo de C = A·B por tamaño y dispositivo")
    log_ticks(ax, sorted(df.n.unique()))
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(fontsize=7)
    figs.append(save(fig, run / "figuras" / "p4_matmul_tiempo.png"))

    cpu = df[df.caso == "cpu-fp32"].set_index("n").t_mediana_ms
    fp32 = df[df.caso == "gpu-fp32"].set_index("n").t_mediana_ms
    tab = df.copy()
    tab["veces_vs_cpu"] = tab.apply(lambda r: cpu.get(r.n) / r.t_mediana_ms if r.n in cpu else None, axis=1)
    tab["veces_vs_gpu_fp32"] = tab.apply(lambda r: fp32.get(r.n) / r.t_mediana_ms
                                         if r.caso in ("gpu-tf32", "gpu-fp16") and r.n in fp32 else None, axis=1)
    # Por operación (estimado): reloj medio × tiempo mediano = millones de ciclos de los SM.
    # Solo en fases de GPU de ≥ 0,5 s, con al menos ~5 muestras de telemetría.
    ok = tab.caso.str.startswith("gpu") & ((tab.t_fin - tab.t_ini) >= 0.5)
    tab.loc[ok, "Mciclos_sm_por_op"] = tab.sm_mhz_media * tab.t_mediana_ms / 1e3
    tab.loc[ok, "J_gpu_por_op"] = tab.gpu_w_media * tab.t_mediana_ms / 1e3
    tab["orden"] = tab.caso.map({c: i for i, c in enumerate(ORDEN_CASOS)})
    cols = [c for c in ["caso", "n", "t_mediana_ms", "t_q1_ms", "t_q3_ms", "gflops", "veces_vs_cpu",
                        "veces_vs_gpu_fp32", "sm_mhz_media", "Mciclos_sm_por_op", "gpu_w_media", "J_gpu_por_op",
                        "gpu_temp_max", "cpu_util_media", "cpu_mhz_media", "cpu_temp_max"] if c in tab.columns]
    out.append("\n## Punto 4 · La misma multiplicación en CPU, GPU y Tensor Cores\n")
    meta = run / "matmul_meta.json"
    if meta.exists():
        m = json.load(open(meta))
        out.append(f"CPU con {m.get('hilos_cpu')} hilos · GPU {m.get('gpu')} (CC {m.get('capacidad_computo')}) · "
                   f"TF32 soportado: {'sí' if m.get('tf32_soportado') else 'no'} · {m.get('reps')} repeticiones "
                   f"tras {m.get('warmup')} de calentamiento.\n")
    out.append(md_table(tab.sort_values(["n", "orden"])[cols]))
    out.append(f"\n![tiempos](figuras/{figs[-1]})")
    e = run / "matmul_error_numerico.json"
    if e.exists():
        err = json.load(open(e))
        out.append("\nError relativo máximo frente a FP64 en CPU (N=1024): "
                   + ", ".join(f"{k} {v:.1e}" for k, v in err.items()))
    tel = run / "matmul_telemetria.csv"
    if tel.exists():
        ph = run / "matmul_phases.jsonl"   # se marca cada caso del N mayor; los N menores van juntos
        fases = [json.loads(l) for l in open(ph)] if ph.exists() else []
        nmax = max((int(f["fase"].rsplit("-", 1)[1]) for f in fases), default=0)
        grandes = [f for f in fases if f["fase"].endswith(f"-{nmax}")]
        corto = {"cpu-fp32": "CPU", "gpu-fp32": "GPU fp32", "gpu-fp16": "GPU fp16", "gpu-fp32+copia": "GPU+copia"}
        marcas = ([{"fase": f"N < {nmax}", "t0": fases[0]["t0"], "t1": grandes[0]["t0"]}]
                  if len(grandes) < len(fases) else [])
        marcas += [dict(f, fase=corto.get(f["fase"].rsplit("-", 1)[0], f["fase"])) for f in grandes]
        figs.append(telemetry_fig(tel, run / "figuras" / "p4_telemetria.png",
                                  f"Reloj, potencia y temperatura durante las multiplicaciones (fases con N = {nmax})",
                                  marks=marcas, horizontal=True))
        out.append(f"\n![telemetría](figuras/{figs[-1]})")
    rz = tabla_motivos_reloj(run, "matmul")
    if rz is not None and len(rz):
        out.append("\n### Por qué el driver limita el reloj de la GPU (% de muestras de cada fase)\n")
        out.append("Bits de `nvmlDeviceGetCurrentClocksEventReasons`: 0x1 GPU inactiva, 0x4 límite de potencia "
                   "por software, 0x8 freno por hardware, 0x20/0x40 térmico, 0x80 freno de potencia por hardware. "
                   "Fases con al menos 3 muestras.\n")
        out.append(md_table(rz))
        raras = rz[(rz.get("pct_inactiva", 0) > 50) & (rz.gpu_util_mediana > 50)] if "pct_inactiva" in rz else rz.iloc[:0]
        if len(raras):
            out.append("\n_Contradicción en los datos: NVML marcó «GPU inactiva» en más de la mitad de las muestras de "
                       + ", ".join(raras.fase) + " aunque la utilización mediana superó el 50 %. "
                       "En esas fases el bit 0x1 no se usa para explicar el reloj._")
    perf = run / "perf_matmul_cpu.txt"
    if perf.exists():
        out.append("\n### Ciclos de la CPU contados por hardware (perf stat, 3 multiplicaciones N=4096)\n")
        out.append("```\n" + "\n".join(l for l in open(perf).read().splitlines() if l.strip()) + "\n```")


def p5_ollama(run, figs, out):
    p = run / "ollama_con_telemetria.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    g = df.groupby(["modelo", "modo"], sort=False).agg(
        tokens_s=("tok_s_gen", "median"), tokens_s_q1=("tok_s_gen", lambda s: s.quantile(.25)),
        tokens_s_q3=("tok_s_gen", lambda s: s.quantile(.75)), tokens_s_prompt=("tok_s_prompt", "median"),
        primer_token_s=("ttft_s", "median"), carga_s=("carga_s", "first"),
        modelo_mib=("size_mib", "first"), en_vram_mib=("size_vram_mib", "first"), pct_gpu=("pct_gpu", "first"),
        sm_mhz=("sm_mhz_media", "median"), gpu_w=("gpu_w_media", "median"), j_token_gpu=("gpu_j_por_token", "median"),
        gpu_temp_max=("gpu_temp_max", "max"), cpu_util=("cpu_util_media", "median"),
        cpu_mhz=("cpu_mhz_media", "median"), cpu_temp_max=("cpu_temp_max", "max"),
        n=("tok_s_gen", "size")).reset_index()
    gpu = g[g.modo == "gpu"].set_index("modelo").tokens_s
    cpu = g[g.modo == "cpu"].set_index("modelo").tokens_s
    veces = [{"modelo": m, "veces_gpu_vs_cpu": gpu[m] / cpu[m]} for m in gpu.index if m in cpu.index]
    out.append("\n## Punto 5 · Modelo de IA local con Ollama: GPU contra CPU\n")
    out.append("`pct_gpu` y `en_vram_mib` son lo que reporta `ollama ps` (parte del modelo en la VRAM).\n")
    out.append(md_table(g))
    if veces:
        out.append("\n" + md_table(pd.DataFrame(veces)))
    fig, ax = plt.subplots(figsize=(6, 3))
    models, modes = list(g.modelo.unique()), [m for m in ("gpu", "cpu") if m in set(g.modo)]
    w = 0.8 / len(modes)
    for j, mode in enumerate(modes):
        s = g[g.modo == mode].set_index("modelo").reindex(models)
        xs = [i + j * w for i in range(len(models))]
        ax.bar(xs, s.tokens_s, width=w - 0.03, color=COLOR_CASO[mode], label=mode.upper(),
               yerr=[s.tokens_s - s.tokens_s_q1, s.tokens_s_q3 - s.tokens_s], capsize=2)
        for x, v in zip(xs, s.tokens_s):
            ax.annotate(f"{v:.0f}", (x, v), ha="center", va="bottom", fontsize=7, color=TXT,
                        xytext=(0, 3), textcoords="offset points")
    ax.set_xticks([i + w * (len(modes) - 1) / 2 for i in range(len(models))], models)
    ax.set(ylabel="tokens/s de generación (mediana)", title="Velocidad de generación por modelo y dispositivo")
    ax.legend(fontsize=7)
    figs.append(save(fig, run / "figuras" / "p5_tokens.png"))
    out.append(f"\n![tokens/s](figuras/{figs[-1]})")
    tel = run / "ollama_telemetria.csv"
    if tel.exists():
        fases = [{"fase": f"{m} {modo.upper()}", "t0": s.t_ini.min(), "t1": s.t_fin.max()}
                 for (m, modo), s in df.groupby(["modelo", "modo"], sort=False)]
        figs.append(telemetry_fig(tel, run / "figuras" / "p5_telemetria.png",
                                  "Reloj, potencia y temperatura durante la inferencia", marks=fases, horizontal=True))
        out.append(f"\n![telemetría](figuras/{figs[-1]})")


def p6_btrfs(run, figs, out):
    p = run / "btrfs.txt"
    if p.exists():
        out.append("\n## Punto 6 · Modelos en un subvolumen Btrfs\n")
        out.append("```\n" + open(p, encoding="utf-8").read().strip() + "\n```")


def p7_nube(run, figs, out):
    p = run / "local_vs_nube_con_energia.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    n_err = int(df.error.notna().sum()) if "error" in df else 0
    if n_err:
        df = df[df.error.isna()]  # fallos de red o credenciales no son desaciertos del modelo
    provs = list(dict.fromkeys(df.proveedor))
    acc = df.pivot_table(index="categoria", columns="proveedor", values="acierto", aggfunc="mean")[provs] * 100
    res = df.groupby("proveedor", sort=False).agg(
        acierto_pct=("acierto", lambda s: 100 * s.mean()), latencia_mediana_s=("latencia_s", "median"),
        tokens_salida_medianos=("tokens_salida", "median"), usd_por_tarea=("costo_usd", "mean"),
        gpu_j_por_tarea=("gpu_energia_j", "mean"), n=("acierto", "size")).reset_index()
    # costo local de la energía de la GPU, si el equipo completó la tarifa y la tasa de cambio
    loc = json.load(open(ROOT / "config" / "precios.json", encoding="utf-8")).get("local", {})
    tarifa, trm = loc.get("tarifa_energia_cop_kwh"), loc.get("tasa_cop_por_usd")
    if tarifa:
        res["cop_por_tarea"] = res.apply(
            lambda r: r.gpu_j_por_tarea * tarifa / 3.6e6 if r.proveedor.startswith("ollama")
            else (r.usd_por_tarea * trm if trm else None), axis=1)
    out.append("\n## Punto 7 · Recomendaciones del profesor: local contra nube por tipo de tarea\n")
    if n_err:
        out.append(f"_Se excluyeron {n_err} peticiones con error de red o de credenciales._\n")
    out.append(md_table(res, floatfmt=".4g"))
    if not tarifa:
        out.append("\n_Costo local en COP: falta `tarifa_energia_cop_kwh` en config/precios.json. "
                   "Costo local de la energía de la GPU = J por tarea × tarifa (COP/kWh) ÷ 3,6·10⁶._")
    nube = res[~res.proveedor.str.startswith("ollama")].dropna(subset=["usd_por_tarea"])
    local = res[res.proveedor.str.startswith("ollama")].dropna(subset=["gpu_j_por_tarea"])
    if len(nube) and len(local):
        out.append("\n### Tarifa de equilibrio\n")
        out.append("Tarifa de energía a la que la GPU local costaría lo mismo por tarea que la nube a precio de lista: "
                   "USD por tarea ÷ (J por tarea ÷ 3,6·10⁶). Cuenta solo la energía de la GPU, no la de la CPU.\n")
        out.append(md_table(pd.DataFrame(
            [{"local": l.proveedor, "nube": c.proveedor, "kwh_por_1000_tareas": 1000 * l.gpu_j_por_tarea / 3.6e6,
              "usd_por_1000_tareas_nube": 1000 * c.usd_por_tarea,
              "equilibrio_usd_kwh": c.usd_por_tarea / (l.gpu_j_por_tarea / 3.6e6)}
             for l in local.itertuples() for c in nube.itertuples()]), floatfmt=".3g"))
    out.append("\n### % de acierto por tipo de tarea\n")
    out.append(md_table(acc.reset_index(), floatfmt=".0f"))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cats = list(acc.index)
    w = 0.8 / len(provs)
    for j, pv in enumerate(provs):
        xs = [i + j * w for i in range(len(cats))]
        ax.bar(xs, acc[pv], width=w - 0.03, color=C[j], label=pv)
        for x, v in zip(xs, acc[pv]):   # etiqueta también en 0 %, que no tiene barra visible
            ax.annotate(f"{v:.0f}", (x, v), ha="center", va="bottom", fontsize=7, color=TXT,
                        xytext=(0, 2), textcoords="offset points")
    ax.set_xticks([i + w * (len(provs) - 1) / 2 for i in range(len(cats))], cats, fontsize=7)
    ax.set(ylabel="% de acierto", ylim=(0, 112), title="Acierto por tipo de tarea y herramienta")
    ax.legend(fontsize=7, ncol=min(len(provs), 4), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figs.append(save(fig, run / "figuras" / "p7_acierto.png"))
    out.append(f"\n![acierto](figuras/{figs[-1]})")


def analizar(run: Path):
    (run / "figuras").mkdir(exist_ok=True)
    figs, out = [], [f"# Resumen de la corrida `{run.name}`\n",
                     "Generado por `scripts/analizar.py` a partir de los datos crudos de esta carpeta.\n"]
    for sec in (p1_gpu, p2_driver, p3_vram, p4_matmul, p5_ollama, p6_btrfs, p7_nube):
        sec(run, figs, out)
    (run / "RESUMEN.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{run / 'RESUMEN.md'}  ({len(figs)} figuras)")


def comparar(runs: list[Path], dest: Path):
    """Tablas lado a lado entre equipos (Fedora nativo y WSL2)."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "figuras").mkdir(exist_ok=True)
    out = ["# Comparación entre equipos\n"]
    mm, llm, rep = [], [], []
    for r in runs:
        info = json.load(open(r / "gpu.json")) if (r / "gpu.json").exists() else {}
        eq = info.get("equipo", {"host": r.name})
        label = f"{info.get('nvml', {}).get('nombre', eq.get('host'))} ({'WSL2' if eq.get('wsl') else 'nativo'})"
        rp = info.get("reposo", {})
        rep.append({"equipo": label, "estado_P_reposo": rp.get("pstate_mas_frecuente"),
                    "W_reposo": rp.get("potencia_w_mediana")})
        if (r / "matmul.csv").exists():
            d = pd.read_csv(r / "matmul.csv")
            d["equipo"] = label
            mm.append(d)
        if (r / "ollama.csv").exists():
            d = pd.read_csv(r / "ollama.csv")
            d["equipo"] = label
            llm.append(d)
    out.append("## Punto 1 · Reposo\n")
    out.append(md_table(pd.DataFrame(rep)))
    if mm:
        d = pd.concat(mm)
        out.append("\n## Punto 4 · ms por multiplicación (mediana)\n")
        out.append(md_table(d.pivot_table(index=["caso", "n"], columns="equipo", values="t_mediana_ms").reset_index(), ".2f"))
        fig, axes = plt.subplots(1, len(mm), figsize=(4 * len(mm), 3.2), sharey=True, squeeze=False)
        for ax, (eqp, s) in zip(axes[0], d.groupby("equipo")):
            for case in [c for c in ORDEN_CASOS if c in set(s.caso)]:
                c = s[s.caso == case]
                ax.plot(c.n, c.t_mediana_ms, color=COLOR_CASO[case], marker=MARK[ORDEN_CASOS.index(case)], label=case)
            ax.set(xscale="log", yscale="log", title=eqp, xlabel="N")
            log_ticks(ax, sorted(s.n.unique()))
        axes[0][0].set_ylabel("ms por multiplicación")
        axes[0][0].legend(fontsize=7)
        fig.savefig(dest / "figuras" / "comparacion_matmul.png")
        plt.close(fig)
        out.append("\n![comparación](figuras/comparacion_matmul.png)")
    if llm:
        d = pd.concat(llm)
        out.append("\n## Punto 5 · tokens/s de generación (mediana)\n")
        out.append(md_table(d.pivot_table(index=["modelo", "modo"], columns="equipo", values="tok_s_gen",
                                          aggfunc="median").reset_index(), ".1f"))
    (dest / "COMPARACION.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(dest / "COMPARACION.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--comparar", help="carpeta destino de la comparación entre corridas")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    if a.comparar:
        comparar(runs, Path(a.comparar))
    else:
        for r in runs:
            analizar(r)


if __name__ == "__main__":
    main()

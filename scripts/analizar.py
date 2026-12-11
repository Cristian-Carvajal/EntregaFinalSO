"""Análisis: tablas (Markdown) y figuras (PNG) a partir de los datos crudos de una corrida.

Uso:
  python scripts/analizar.py results/<corrida>                 # una corrida
  python scripts/analizar.py results/<A> results/<B> --comparar results/comparacion

Escribe <corrida>/RESUMEN.md y <corrida>/figuras/*.png. Con --comparar, une las
corridas (por ejemplo Fedora nativo y WSL2) en tablas lado a lado.
Las figuras regeneran todo desde los CSV: no hay números escritos a mano.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Paleta categórica validada (orden fijo; el color sigue a la entidad, no al rango)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
COLOR_CASO = {"gpu-fp32": C[0], "cpu-fp32": C[1], "gpu-fp16": C[2], "gpu-fp32+copia": C[3],
              "gpu": C[0], "cpu": C[1]}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "text.color": TXT,
})


def log_ticks(ax, values):
    """Marcas solo en los valores medidos; sin etiquetas menores superpuestas."""
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(values, [str(int(v)) for v in values])


def color_for(name, i):
    return COLOR_CASO.get(name, C[i % len(C)])


def md_table(df: pd.DataFrame, floatfmt=".2f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt) if len(df) else "_sin datos_"


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path.name


# ---------------------------------------------------------------- secciones
def sec_gpu(run, out):
    p = run / "gpu_info.json"
    if not p.exists():
        return
    d = json.load(open(p))
    nv, cu, eq = d.get("nvml", {}), d.get("cuda", {}), d.get("equipo", {})
    rows = [("Equipo", eq.get("host")), ("SO / kernel", f"{eq.get('os')} / {eq.get('kernel')}"),
            ("WSL2", eq.get("wsl")), ("CPU", eq.get("cpu")), ("GPU", nv.get("nombre")),
            ("Driver", nv.get("driver")), ("CUDA (driver / runtime)", f"{nv.get('cuda_driver')} / {cu.get('cuda_runtime')}"),
            ("VRAM total (MiB)", nv.get("vram_total_mib")), ("Capacidad de cómputo", cu.get("capacidad_computo")),
            ("Multiprocesadores (SM)", cu.get("multiprocesadores_sm")), ("Reloj SM máx (MHz)", nv.get("sm_mhz_max")),
            ("Límite de potencia (W)", nv.get("limite_potencia_w")), ("Estado P en reposo", f"P{nv.get('pstate')}"),
            ("PCIe actual", f"Gen{nv.get('pcie_gen_actual')} x{nv.get('pcie_ancho_actual')}")]
    out.append("## E1 · Características de la GPU\n")
    out.append(md_table(pd.DataFrame(rows, columns=["Dato", "Valor"])))


def sec_vram(run, figs, out):
    p = run / "vram_alloc.csv"
    if p.exists():
        df = pd.read_csv(p)
        res = json.load(open(run / "vram_alloc_resumen.json"))
        if res.get("oom"):
            res["oom"] = res["oom"].split(".")[0]  # primera oración del error
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].plot(df.pedido_mib, df.nvml_usado_mib, color=C[0], marker="o", markersize=3, label="usada según el driver (NVML)")
        ax[0].plot(df.pedido_mib, df.pedido_mib + res["antes_mib"], color=C[1], linestyle="--", label="lo pedido + uso previo")
        ax[0].set(xlabel="MiB pedidos por el proceso", ylabel="MiB", title="VRAM pedida contra VRAM usada")
        ax[0].legend(fontsize=7)
        ax[1].plot(df.pedido_mib, df.t_bloque_ms, color=C[0], marker="o", markersize=3)
        ax[1].set(xlabel="MiB pedidos por el proceso", ylabel="ms por bloque", title="Tiempo de cada reserva", yscale="log")
        figs.append(save(fig, run / "figuras" / "e2_vram_reserva.png"))
        out.append("\n## E2 · Reserva de VRAM\n")
        out.append(md_table(pd.DataFrame([res])))
        out.append(f"\n![reserva](figuras/{figs[-1]})")
    p = run / "vram_bandwidth.csv"
    if p.exists():
        df = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
        for ax, d in zip(axes, ["H2D", "D2H"]):
            for i, mem in enumerate(["paginable", "fijada"]):
                s = df[(df.direccion == d) & (df.memoria_host == mem)]
                ax.errorbar(s.tam_mib, s.gbs_mediana, yerr=[s.gbs_mediana - s.gbs_q1, s.gbs_q3 - s.gbs_mediana],
                            color=C[i], marker=MARK[i], capsize=2, label=f"memoria {mem}")
            ax.set(xscale="log", xlabel="tamaño de la copia (MiB)",
                   title="CPU → GPU (H2D)" if d == "H2D" else "GPU → CPU (D2H)")
        axes[0].set_ylabel("GB/s (mediana, barras = IQR)")
        axes[0].legend(fontsize=7)
        figs.append(save(fig, run / "figuras" / "e2_ancho_banda.png"))
        out.append("\n### Ancho de banda CPU↔GPU\n")
        out.append(md_table(df))
        out.append(f"\n![ancho de banda](figuras/{figs[-1]})")


def sec_matmul(run, figs, out):
    p = run / "matmul_con_telemetria.csv"
    if not p.exists():
        p = run / "matmul.csv"
        if not p.exists():
            return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, (case, s) in enumerate(df.groupby("caso", sort=False)):
        ax.plot(s.n, s.gflops, color=color_for(case, i), marker=MARK[i], label=case)
    ax.set(xscale="log", yscale="log", xlabel="tamaño de la matriz N (N×N)", ylabel="GFLOP/s (mediana)",
           title="Multiplicación de matrices: rendimiento por tamaño")
    log_ticks(ax, sorted(df.n.unique()))
    ax.legend(fontsize=7)
    figs.append(save(fig, run / "figuras" / "e3_matmul_gflops.png"))
    # aceleración frente a la CPU en cada N
    base = df[df.caso == "cpu-fp32"].set_index("n").t_mediana_ms
    tab = df.copy()
    tab["aceleracion_vs_cpu"] = tab.apply(lambda r: base.get(r.n) / r.t_mediana_ms if r.n in base else None, axis=1)
    # Por operación (estimado): potencia media × tiempo mediano y reloj medio × tiempo mediano.
    # Solo en casos de GPU y en fases de ≥ 0,5 s (al menos ~5 muestras de telemetría).
    if {"sm_mhz_media", "gpu_w_media", "t_ini", "t_fin"} <= set(tab.columns):
        ok = tab.caso.str.startswith("gpu") & ((tab.t_fin - tab.t_ini) >= 0.5)
        tab.loc[ok, "j_gpu_por_op_est"] = tab.gpu_w_media * tab.t_mediana_ms / 1e3
        tab.loc[ok, "Mciclos_sm_por_op_est"] = tab.sm_mhz_media * tab.t_mediana_ms / 1e3
    cols = [c for c in ["caso", "n", "t_mediana_ms", "t_q1_ms", "t_q3_ms", "gflops", "aceleracion_vs_cpu",
                        "gpu_w_media", "j_gpu_por_op_est", "sm_mhz_media", "Mciclos_sm_por_op_est",
                        "gpu_temp_max", "cpu_util_media", "cpu_energia_j"] if c in tab.columns]
    out.append("\n## E3 · Multiplicación de matrices CPU contra GPU\n")
    out.append(md_table(tab[cols].sort_values(["n", "caso"])))
    out.append(f"\n![matmul](figuras/{figs[-1]})")
    e = run / "matmul_error_numerico.json"
    if e.exists():
        out.append(f"\nError relativo máximo frente a FP64 (N=1024, referencia en CPU): `{json.load(open(e))}`")
    tel = run / "matmul_telemetria.csv"
    if tel.exists():
        fig_name = telemetry_fig(tel, run / "figuras" / "e3_telemetria.png", "Telemetría durante E3")
        figs.append(fig_name)
        out.append(f"\n![telemetría](figuras/{fig_name})")
    rz = tabla_motivos_reloj(run, "matmul")
    if rz is not None and len(rz):
        out.append("\n### Motivos de reducción del reloj de la GPU por fase (% de muestras)\n")
        out.append("Bits que devuelve NVML (`nvmlDeviceGetCurrentClocksEventReasons`): 0x1 GPU inactiva, "
                   "0x4 límite de potencia por software, 0x8 freno por hardware, 0x20/0x40 térmico, "
                   "0x80 freno de potencia por hardware. Fases con al menos 3 muestras.\n")
        out.append(md_table(rz))


MOTIVOS_RELOJ = {0x1: "inactiva", 0x4: "lim_potencia_sw", 0x8: "freno_hw",
                 0x20: "termico_sw", 0x40: "termico_hw", 0x80: "freno_potencia_hw"}


def tabla_motivos_reloj(run, nombre):
    """% de muestras de cada fase con cada motivo de reducción de reloj (NVML), desde los datos crudos."""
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
        fila = {"fase": p["fase"], "muestras": len(w), "sm_mhz_mediana": w.sm_mhz.median(),
                "gpu_w_mediana": w.gpu_w.median(), "gpu_util_mediana": w.gpu_util.median()}
        for b, nom in MOTIVOS_RELOJ.items():
            fila[f"pct_{nom}"] = 100 * ((bits & b) > 0).mean()
        filas.append(fila)
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    # se omiten los motivos que no aparecen en ninguna fase
    return df[[c for c in df.columns if not c.startswith("pct_") or df[c].any()]]


def telemetry_fig(tel, path, title):
    """Tres paneles con eje x común (no se mezclan escalas en un mismo eje)."""
    t = pd.read_csv(tel)
    t["s"] = t.t - t.t.iloc[0]
    panels = [("gpu_w", "potencia GPU (W)"), ("sm_mhz", "reloj SM (MHz)"), ("gpu_temp_c", "temperatura GPU (°C)")]
    if t.get("cpu_util") is not None and t.cpu_util.notna().any():
        panels.append(("cpu_util", "uso de CPU (%)"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 1.4 * len(panels) + 0.5), sharex=True)
    for ax, (col, lab) in zip(axes, panels):
        if col in t and t[col].notna().any():
            ax.plot(t.s, t[col], color=C[1] if col == "cpu_util" else C[0], linewidth=1.2)
        ax.set_ylabel(lab, fontsize=7)
    axes[0].set_title(title)
    axes[-1].set_xlabel("segundos desde el inicio")
    return save(fig, path).split("/")[-1]


def sec_llm(run, figs, out, tag="llm"):
    p = run / f"{tag}_con_telemetria.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    g = df.groupby(["modelo", "config"], sort=False).agg(
        tok_s_gen=("tok_s_gen", "median"), tok_s_q1=("tok_s_gen", lambda s: s.quantile(.25)),
        tok_s_q3=("tok_s_gen", lambda s: s.quantile(.75)), tok_s_prompt=("tok_s_prompt", "median"),
        ttft_s=("ttft_s", "median"), carga_s=("carga_s_inicial", "first"), n=("tok_s_gen", "size"),
        modelo_mib=("size_mib", "first"), vram_mib=("size_vram_mib", "first"), pct_gpu=("pct_gpu", "first"),
        gpu_w=("gpu_w_media", "median"), j_token_gpu=("gpu_j_por_token", "median"),
        j_token_cpu=("cpu_j_por_token", "median"), temp_max=("gpu_temp_max", "max"),
        cpu_util=("cpu_util_media", "median")).reset_index()
    titulo = {"llm": "E4a · Modelo de lenguaje local: GPU contra CPU",
              "offload": "E4b · Descarga parcial de capas a la GPU",
              "hilos": "E4c · Escalamiento con hilos de CPU"}[tag]
    out.append(f"\n## {titulo}\n")
    out.append(md_table(g))
    if tag == "llm":
        fig, ax = plt.subplots(figsize=(6, 3))
        models = list(g.modelo.unique())
        configs = list(g.config.unique())
        w = 0.8 / len(configs)
        for j, cfg in enumerate(configs):
            s = g[g.config == cfg].set_index("modelo").reindex(models)
            xs = [i + j * w for i in range(len(models))]
            ax.bar(xs, s.tok_s_gen, width=w - 0.03, color=color_for(cfg, j), label=cfg,
                   yerr=[s.tok_s_gen - s.tok_s_q1, s.tok_s_q3 - s.tok_s_gen], capsize=2)
            for x, v in zip(xs, s.tok_s_gen):
                ax.annotate(f"{v:.0f}", (x, v), ha="center", va="bottom", fontsize=7, color=TXT,
                            xytext=(0, 3), textcoords="offset points")
        ax.set_xticks([i + w * (len(configs) - 1) / 2 for i in range(len(models))], models)
        ax.set(ylabel="tokens/s de generación (mediana)", title="Velocidad de generación por modelo")
        ax.legend(fontsize=7)
        figs.append(save(fig, run / "figuras" / "e4a_tokens_gpu_cpu.png"))
    elif tag == "offload":
        g2 = g.copy()
        g2["capas"] = g2.config.str.extract(r"capas-(\d+)").astype(float)
        g2["total"] = g2.config.str.extract(r"/(\d+)").astype(float)
        fig, ax = plt.subplots(figsize=(6, 3))
        for i, (m, s) in enumerate(g2.groupby("modelo")):
            s = s.sort_values("capas")
            ax.plot(100 * s.capas / s.total, s.tok_s_gen, color=C[i], marker=MARK[i], label=m)
        ax.set(xlabel="% de capas del modelo en la GPU", ylabel="tokens/s de generación",
               title="Velocidad según la fracción del modelo en VRAM")
        ax.legend(fontsize=7)
        figs.append(save(fig, run / "figuras" / "e4b_descarga_parcial.png"))
    elif tag == "hilos":
        g2 = g.copy()
        g2["hilos"] = g2.config.str.extract(r"cpu-(\d+)hilos").astype(float)
        fig, ax = plt.subplots(figsize=(6, 3))
        for i, (m, s) in enumerate(g2.groupby("modelo")):
            s = s.sort_values("hilos")
            ax.plot(s.hilos, s.tok_s_gen, color=C[1], marker=MARK[i], label=m)
        ax.set(xlabel="hilos de CPU (num_thread)", ylabel="tokens/s de generación",
               title="Generación en CPU según el número de hilos")
        ax.set_xticks(sorted(g2.hilos.dropna().unique()))
        ax.legend(fontsize=7)
        figs.append(save(fig, run / "figuras" / "e4c_hilos_cpu.png"))
    out.append(f"\n![{tag}](figuras/{figs[-1]})")


def sec_conc(run, figs, out):
    p = run / "concurrencia_lotes.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    g = df.groupby("clientes").agg(tok_s_agregado=("tok_s_agregado", "median"),
                                   latencia_mediana_s=("latencia_mediana_s", "median"),
                                   latencia_max_s=("latencia_max_s", "median"),
                                   tok_s_por_cliente=("tok_s_por_cliente_mediana", "median"),
                                   gpu_w=("gpu_w_media", "median"), n=("rep", "size")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(g.clientes, g.tok_s_agregado, color=C[0], marker="o")
    ax[0].set(xlabel="clientes simultáneos", ylabel="tokens/s (todos los clientes)", title="Rendimiento agregado")
    ax[1].plot(g.clientes, g.latencia_mediana_s, color=C[0], marker="o", label="mediana")
    ax[1].plot(g.clientes, g.latencia_max_s, color=C[1], marker="s", label="máxima")
    ax[1].set(xlabel="clientes simultáneos", ylabel="segundos por petición", title="Latencia por petición")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xticks(g.clientes)
    figs.append(save(fig, run / "figuras" / "e5_concurrencia.png"))
    out.append(f"\n## E5 · Peticiones concurrentes (OLLAMA_NUM_PARALLEL={df.server_parallel.iloc[0]})\n")
    out.append(md_table(g))
    out.append(f"\n![concurrencia](figuras/{figs[-1]})")


def sec_nube(run, figs, out):
    p = run / "local_vs_nube_con_energia.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    n_err = int(df.error.notna().sum()) if "error" in df else 0
    if n_err:
        df = df[df.error.isna()]  # fallos de red o credenciales no son desaciertos del modelo
    acc = df.pivot_table(index="categoria", columns="proveedor", values="acierto", aggfunc="mean") * 100
    res = df.groupby("proveedor").agg(acierto_pct=("acierto", lambda s: 100 * s.mean()),
                                      latencia_mediana_s=("latencia_s", "median"),
                                      tokens_salida_medianos=("tokens_salida", "median"),
                                      costo_total_usd=("costo_usd", "sum"),
                                      gpu_energia_total_j=("gpu_energia_j", "sum"),
                                      n=("acierto", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    provs, cats = list(acc.columns), list(acc.index)
    w = 0.8 / len(provs)
    for j, pv in enumerate(provs):
        xs = [i + j * w for i in range(len(cats))]
        ax.bar(xs, acc[pv], width=w - 0.03, color=C[j], label=pv)
    ax.set_xticks([i + w * (len(provs) - 1) / 2 for i in range(len(cats))], cats, fontsize=7)
    ax.set(ylabel="% de acierto", ylim=(0, 105), title="Acierto por tipo de tarea y proveedor")
    ax.legend(fontsize=7, ncol=min(len(provs), 4), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figs.append(save(fig, run / "figuras" / "e6_acierto.png"))
    out.append("\n## E6 · Local contra nube\n")
    if n_err:
        out.append(f"_Se excluyeron {n_err} peticiones con error de red o de credenciales._\n")
    out.append(md_table(res, floatfmt=".4g"))
    out.append("\n### % de acierto por categoría\n")
    out.append(md_table(acc.reset_index(), floatfmt=".0f"))
    out.append(f"\n![acierto](figuras/{figs[-1]})")


def sec_texto(run, out):
    for name, title in [("strace_resumen.txt", "E7 · Llamadas al sistema de un programa CUDA (strace -c)"),
                        ("strace_lanzamientos.txt", "E7 · ioctl según el número de lanzamientos a la GPU"),
                        ("perf_matmul_cpu.txt", "E7 · Contadores de hardware de la CPU (perf stat)")]:
        p = run / name
        if p.exists():
            out.append(f"\n## {title}\n\n```\n" + "\n".join(open(p).read().splitlines()[:25]) + "\n```")


def analizar(run: Path):
    (run / "figuras").mkdir(exist_ok=True)
    figs, out = [], [f"# Resumen de la corrida `{run.name}`\n",
                     "Generado por `scripts/analizar.py` a partir de los CSV de esta carpeta.\n"]
    sec_gpu(run, out)
    sec_vram(run, figs, out)
    sec_matmul(run, figs, out)
    for tag in ("llm", "offload", "hilos"):
        sec_llm(run, figs, out, tag)
    sec_conc(run, figs, out)
    sec_nube(run, figs, out)
    sec_texto(run, out)
    (run / "RESUMEN.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{run / 'RESUMEN.md'}  ({len(figs)} figuras)")


def comparar(runs: list[Path], dest: Path):
    """Tablas lado a lado entre equipos (p. ej. Fedora nativo contra WSL2)."""
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "figuras").mkdir(exist_ok=True)
    out = ["# Comparación entre equipos\n"]
    mm, llm = [], []
    for r in runs:
        eq = json.load(open(r / "gpu_info.json"))["equipo"] if (r / "gpu_info.json").exists() else {"host": r.name}
        label = f"{eq.get('host')} ({'WSL2' if eq.get('wsl') else 'nativo'})"
        if (r / "matmul.csv").exists():
            d = pd.read_csv(r / "matmul.csv")
            d["equipo"] = label
            mm.append(d)
        if (r / "llm_con_telemetria.csv").exists():
            d = pd.read_csv(r / "llm_con_telemetria.csv")
            d["equipo"] = label
            llm.append(d)
    if mm:
        d = pd.concat(mm)
        out.append("## E3 · GFLOP/s (mediana)\n")
        out.append(md_table(d.pivot_table(index=["caso", "n"], columns="equipo", values="gflops").reset_index(), ".1f"))
        fig, axes = plt.subplots(1, len(mm), figsize=(4 * len(mm), 3.2), sharey=True, squeeze=False)
        for ax, (eqp, s) in zip(axes[0], d.groupby("equipo")):
            for i, (case, c) in enumerate(s.groupby("caso", sort=False)):
                ax.plot(c.n, c.gflops, color=color_for(case, i), marker=MARK[i], label=case)
            ax.set(xscale="log", yscale="log", title=eqp, xlabel="N")
            log_ticks(ax, sorted(s.n.unique()))
        axes[0][0].set_ylabel("GFLOP/s")
        axes[0][0].legend(fontsize=7)
        fig.savefig(dest / "figuras" / "comparacion_matmul.png")
        plt.close(fig)
        out.append("\n![comparación matmul](figuras/comparacion_matmul.png)")
    if llm:
        d = pd.concat(llm)
        out.append("\n## E4a · tokens/s de generación (mediana)\n")
        out.append(md_table(d.pivot_table(index=["modelo", "config"], columns="equipo", values="tok_s_gen",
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

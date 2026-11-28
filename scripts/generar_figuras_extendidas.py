"""
Script para generar las figuras de la Fase de Análisis Extendido:
1. Curvas de subopt (media + banda +-1 std, y mediana) por escenario (n0-30k, n0-60k, n1-60k).
2. Boxplots por escenario (subopt final y capturas finales).
3. Barras de fracción de semillas con subopt < 2.
"""

import csv
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Configuración visual para figuras de publicación
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def cargar_series_evaluacion(ruta_base: Path, algos: List[str]) -> Tuple[List[int], Dict[str, np.ndarray]]:
    """Carga la matriz de subopt (semillas x evaluaciones) para cada algoritmo."""
    episodios = []
    series = {}

    for algo in algos:
        mat_subopt = []
        for s in range(10):
            p = ruta_base / algo / f"seed{s}" / "evaluaciones.csv"
            eps = []
            subs = []
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    r = csv.DictReader(f)
                    for row in r:
                        eps.append(int(row["episodio"]))
                        s_val = row.get("subopt_v_s0", "")
                        subs.append(float(s_val) if s_val != "" else np.nan)
            if not episodios and eps:
                episodios = eps
            mat_subopt.append(subs)
        series[algo] = np.array(mat_subopt)

    return episodios, series


def cargar_capturas_y_subopt_final(ruta_base: Path, algos: List[str], num_eps: int) -> Tuple[Dict[str, List[float]], Dict[str, List[int]]]:
    """Carga los valores finales de subopt y capturas en los ultimos 1k episodios."""
    subopt_final = {a: [] for a in algos}
    caps_final = {a: [] for a in algos}

    for algo in algos:
        for s in range(10):
            p_eval = ruta_base / algo / f"seed{s}" / "evaluaciones.csv"
            p_met = ruta_base / algo / f"seed{s}" / "metricas.csv"

            # Subopt final
            if p_eval.exists():
                subs = []
                with open(p_eval, "r", encoding="utf-8") as f:
                    r = csv.DictReader(f)
                    for row in r:
                        v = row.get("subopt_v_s0", "")
                        if v != "":
                            subs.append(float(v))
                if subs:
                    subopt_final[algo].append(subs[-1])

            # Capturas ult 1k
            if p_met.exists():
                c_1k = 0
                with open(p_met, "r", encoding="utf-8") as f:
                    r = csv.reader(f)
                    for idx, row in enumerate(r):
                        if idx >= (num_eps - 1000):
                            if len(row) > 4 and row[4].strip().lower() == "captura":
                                c_1k += 1
                caps_final[algo].append(c_1k)

    return subopt_final, caps_final


def figura_curvas_subopt(dir_salida: Path):
    """Genera panel 1x3 con las curvas de subopt por escenario."""
    escenarios = [
        ("Nivel 0 (30.000 eps)", Path("resultados/nivel0"), 30000),
        ("Nivel 0 (60.000 eps)", Path("resultados/nivel0_60k"), 60000),
        ("Nivel 1 (60.000 eps)", Path("resultados/nivel1"), 60000),
    ]
    algos = ["qlearning", "sarsa", "montecarlo"]
    colores = {
        "qlearning": "#1f77b4",  # azul
        "sarsa": "#2ca02c",      # verde
        "montecarlo": "#9467bd", # violeta
    }
    etiquetas = {
        "qlearning": "Q-Learning",
        "sarsa": "SARSA",
        "montecarlo": "Monte Carlo",
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

    for idx, (titulo, ruta, n_eps) in enumerate(escenarios):
        ax = axes[idx]
        eps, series = cargar_series_evaluacion(ruta, algos)
        eps_arr = np.array(eps)

        for algo in algos:
            data = series[algo]  # (10, num_evals)
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0, ddof=1)
            median = np.nanmedian(data, axis=0)
            c = colores[algo]
            lbl = etiquetas[algo]

            # Media y banda +-1 std
            ax.plot(eps_arr, mean, color=c, lw=2.2, label=f"{lbl} (Media)")
            ax.fill_between(eps_arr, np.maximum(0, mean - std), mean + std, color=c, alpha=0.18)

            # Mediana
            ax.plot(eps_arr, median, color=c, lw=1.8, ls="--", alpha=0.85, label=f"{lbl} (Mediana)")

        # Líneas de referencia
        ax.axhline(5.0, color="#d62728", ls=":", lw=1.2, alpha=0.8, label="Umbral Subopt < 5.0")
        ax.axhline(2.0, color="#ff7f0e", ls="-.", lw=1.2, alpha=0.8, label="Convergencia Subopt < 2.0")

        ax.set_title(titulo, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Episodio de Entrenamiento", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Subóptima $V^*(s_0) - V^\\pi(s_0)$", fontsize=11)
        ax.set_ylim(-0.5, 30.0)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Leyenda solo en el primer subplot o compartida
        if idx == 2:
            handles, labels = ax.get_legend_handles_labels()
            # Ordenar leyenda limpia
            ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    plt.suptitle("Dinámica de Convergencia de Subóptima $subopt\\_v\\_s0$ (Media ± Desv y Mediana)", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_p = dir_salida / "curvas_subopt_escenarios.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardada figura: {out_p}")


def figura_boxplots(dir_salida: Path):
    """Genera boxplots de subopt final y capturas por escenario."""
    escenarios = [
        ("N0 (30k)", Path("resultados/nivel0"), 30000),
        ("N0 (60k)", Path("resultados/nivel0_60k"), 60000),
        ("N1 (60k)", Path("resultados/nivel1"), 60000),
    ]
    algos = ["qlearning", "sarsa", "montecarlo"]
    etiquetas = {"qlearning": "Q-Learning", "sarsa": "SARSA", "montecarlo": "Monte Carlo"}
    colores = ["#1f77b4", "#2ca02c", "#9467bd"]

    # 1. Boxplot Subopt Final
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pos = 1
    ticks = []
    tick_labels = []

    for nom_esc, ruta, n_eps in escenarios:
        subopt_dict, _ = cargar_capturas_y_subopt_final(ruta, algos, n_eps)
        data = [subopt_dict[a] for a in algos]

        bp = ax.boxplot(data, positions=[pos, pos + 1, pos + 2], widths=0.6, patch_artist=True,
                        boxprops=dict(facecolor="white", color="#444444"),
                        medianprops=dict(color="red", lw=2),
                        whiskerprops=dict(color="#444444"),
                        capprops=dict(color="#444444"),
                        flierprops=dict(marker="o", color="#444444", alpha=0.6))

        for patch, color in zip(bp["boxes"], colores):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        ticks.append(pos + 1)
        tick_labels.append(nom_esc)
        pos += 4

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=12, fontweight="bold")
    ax.set_ylabel("Subóptima Final $V^*(s_0) - V^\\pi(s_0)$", fontsize=12)
    ax.set_title("Distribución de Subóptima Final entre 10 Semillas por Escenario", fontsize=14, fontweight="bold", pad=12)
    ax.axhline(2.0, color="#ff7f0e", ls="-.", lw=1.2, label="Umbral Subopt < 2.0")
    ax.axhline(5.0, color="#d62728", ls=":", lw=1.2, label="Umbral Subopt < 5.0")

    # Leyenda personalizada
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colores[0], alpha=0.65, label="Q-Learning"),
        Patch(facecolor=colores[1], alpha=0.65, label="SARSA"),
        Patch(facecolor=colores[2], alpha=0.65, label="Monte Carlo"),
        plt.Line2D([0], [0], color="red", lw=2, label="Mediana"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_p = dir_salida / "boxplots_subopt_escenarios.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardada figura: {out_p}")

    # 2. Boxplot Capturas Finales
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pos = 1
    ticks = []
    tick_labels = []

    for nom_esc, ruta, n_eps in escenarios:
        _, caps_dict = cargar_capturas_y_subopt_final(ruta, algos, n_eps)
        data = [caps_dict[a] for a in algos]

        bp = ax.boxplot(data, positions=[pos, pos + 1, pos + 2], widths=0.6, patch_artist=True,
                        boxprops=dict(facecolor="white", color="#444444"),
                        medianprops=dict(color="black", lw=2),
                        whiskerprops=dict(color="#444444"),
                        capprops=dict(color="#444444"),
                        flierprops=dict(marker="o", color="#444444", alpha=0.6))

        for patch, color in zip(bp["boxes"], colores):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)

        ticks.append(pos + 1)
        tick_labels.append(nom_esc)
        pos += 4

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=12, fontweight="bold")
    ax.set_ylabel("Capturas por el Gato (Últimos 1.000 Episodios)", fontsize=12)
    ax.set_title("Seguridad Epilogal: Distribución de Capturas Finales por Escenario", fontsize=14, fontweight="bold", pad=12)

    legend_elements = [
        Patch(facecolor=colores[0], alpha=0.65, label="Q-Learning"),
        Patch(facecolor=colores[1], alpha=0.65, label="SARSA (Mayor Seguridad)"),
        Patch(facecolor=colores[2], alpha=0.65, label="Monte Carlo"),
        plt.Line2D([0], [0], color="black", lw=2, label="Mediana"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_p = dir_salida / "boxplots_capturas_escenarios.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardada figura: {out_p}")


def figura_barras_fraccion_subopt2(dir_salida: Path):
    """Genera gráfico de barras de fracción de semillas con subopt < 2."""
    escenarios = [
        ("Nivel 0\n(30k eps)", Path("resultados/nivel0"), 30000),
        ("Nivel 0\n(60k eps)", Path("resultados/nivel0_60k"), 60000),
        ("Nivel 1\n(60k eps)", Path("resultados/nivel1"), 60000),
    ]
    algos = ["qlearning", "sarsa", "montecarlo"]
    etiquetas = ["Q-Learning", "SARSA", "Monte Carlo"]
    colores = ["#1f77b4", "#2ca02c", "#9467bd"]

    fracciones = {a: [] for a in algos}

    for nom_esc, ruta, n_eps in escenarios:
        subopt_dict, _ = cargar_capturas_y_subopt_final(ruta, algos, n_eps)
        for a in algos:
            vals = subopt_dict[a]
            frac = sum(1 for v in vals if v < 2.0) / len(vals) if vals else 0.0
            fracciones[a].append(frac * 100.0)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(escenarios))
    ancho = 0.25

    for idx, a in enumerate(algos):
        offset = (idx - 1) * ancho
        bars = ax.bar(x + offset, fracciones[a], ancho, label=etiquetas[idx], color=colores[idx], alpha=0.85, edgecolor="#333333", lw=1)

        # Anotación en cada barra
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in escenarios], fontsize=11, fontweight="bold")
    ax.set_ylabel("Semillas con Subóptima Final < 2.0 (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title("Fracción de Semillas con Convergencia Casi Óptima ($subopt < 2.0$)", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=10.5, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    plt.tight_layout()
    out_p = dir_salida / "barras_fraccion_subopt2.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Guardada figura: {out_p}")


def main():
    dir_salida = Path("informe_final/figuras")
    dir_salida.mkdir(parents=True, exist_ok=True)
    dir_res = Path("resultados/figuras")
    dir_res.mkdir(parents=True, exist_ok=True)

    figura_curvas_subopt(dir_salida)
    figura_boxplots(dir_salida)
    figura_barras_fraccion_subopt2(dir_salida)

    # Copiar también a resultados/figuras
    import shutil
    for f in dir_salida.glob("*.png"):
        shutil.copy(f, dir_res / f.name)


if __name__ == "__main__":
    main()

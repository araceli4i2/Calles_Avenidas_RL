"""
Script de análisis comparativo entre el piloto de 30.000 episodios y el de 60.000 episodios en Nivel 1.
Evalúa si la pendiente de subopt_v_s0 se estabiliza (~0) entre los episodios 50.000 y 60.000,
y si los 60.000 episodios aportan una mejora significativa que justifique duplicar el coste computacional.
"""

import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))


def analizar_comparativa():
    print("=" * 88)
    print("ANÁLISIS COMPARATIVO PILOTO NIVEL 1: 30.000 vs 60.000 EPISODIOS")
    print("=" * 88)

    dir_30k = Path("resultados/piloto_nivel1")
    dir_60k = Path("resultados/piloto_nivel1_60k")

    algoritmos = ["sarsa", "qlearning"]
    nombres = {"sarsa": "SARSA", "qlearning": "Q-Learning"}
    colores = {"sarsa": "#2ca02c", "qlearning": "#1f77b4"}

    resultados = {}

    for algo in algoritmos:
        csv_30k = dir_30k / algo / "seed0" / "evaluaciones.csv"
        csv_60k = dir_60k / algo / "seed0" / "evaluaciones.csv"

        def leer_evals(path):
            eps, subs, tasas = [], [], []
            with open(path, "r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    if row["subopt_v_s0"]:
                        eps.append(int(row["episodio"]))
                        subs.append(float(row["subopt_v_s0"]))
                        tasas.append(float(row["tasa_salida"]))
            return np.array(eps), np.array(subs), np.array(tasas)

        eps_30, subs_30, tasas_30 = leer_evals(csv_30k)
        eps_60, subs_60, tasas_60 = leer_evals(csv_60k)

        # Regresión tramo 20k-30k en 30k
        m_20_30 = (eps_30 >= 20000) & (eps_30 <= 30000)
        fit_30 = np.polyfit(eps_30[m_20_30], subs_30[m_20_30], 1)
        slope_30_1k = fit_30[0] * 1000.0

        # Regresión tramo 50k-60k en 60k
        m_50_60 = (eps_60 >= 50000) & (eps_60 <= 60000)
        fit_60 = np.polyfit(eps_60[m_50_60], subs_60[m_50_60], 1)
        slope_60_1k = fit_60[0] * 1000.0

        # R^2 de 50k-60k
        y_pred_60 = np.polyval(fit_60, eps_60[m_50_60])
        ss_tot = np.sum((subs_60[m_50_60] - np.mean(subs_60[m_50_60]))**2)
        ss_res = np.sum((subs_60[m_50_60] - y_pred_60)**2)
        r2_60 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        val_final_30k = float(subs_30[-1])
        val_ep30k_en_60k = float(subs_60[np.where(eps_60 == 30000)[0][0]]) if 30000 in eps_60 else None
        val_final_60k = float(subs_60[-1])
        mejora_neta = val_final_30k - val_final_60k

        resultados[algo] = {
            "val_final_30k": val_final_30k,
            "val_ep30k_en_60k": val_ep30k_en_60k,
            "val_final_60k": val_final_60k,
            "mejora_neta": mejora_neta,
            "slope_30_1k": slope_30_1k,
            "slope_60_1k": slope_60_1k,
            "r2_60": r2_60,
            "eps_30": eps_30,
            "subs_30": subs_30,
            "eps_60": eps_60,
            "subs_60": subs_60,
        }

    print(f"\n{'Algoritmo':<15} | {'subopt @ 30k':<14} | {'subopt @ 60k':<14} | {'Mejora Delta':<14} | {'Pend. (20k-30k)':<18} | {'Pend. (50k-60k)'}")
    print("-" * 100)
    for algo in algoritmos:
        r = resultados[algo]
        print(
            f"{nombres[algo]:<15} | {r['val_final_30k']:>12.4f}  | {r['val_final_60k']:>12.4f}  | "
            f"{r['mejora_neta']:>+12.4f}  | {r['slope_30_1k']:>+15.4f}/1k | {r['slope_60_1k']:>+15.4f}/1k"
        )

    # Generar figura comparativa
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)
    for i, algo in enumerate(algoritmos):
        ax = axes[i]
        r = resultados[algo]
        ax.plot(r["eps_30"], r["subs_30"], label="Piloto 30k", color="gray", linestyle="--", linewidth=1.8, alpha=0.8)
        ax.plot(r["eps_60"], r["subs_60"], label="Piloto 60k", color=colores[algo], linewidth=2.0)
        ax.axvline(30000, color="red", linestyle=":", alpha=0.7, label="Límite 30k")
        ax.axhline(5.0, color="black", linestyle=":", alpha=0.5, label="Umbral 5.0")
        ax.set_title(f"{nombres[algo]}: Suboptimalidad s0 (30k vs 60k)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Episodios", fontsize=10)
        ax.set_ylabel(r"$\mathrm{subopt}(s_0)$", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    ruta_fig = dir_60k / "fig_comparativa_30k_vs_60k.png"
    plt.savefig(ruta_fig, bbox_inches="tight")
    plt.close()
    print(f"\nFigura comparativa guardada en: {ruta_fig}")


if __name__ == "__main__":
    analizar_comparativa()

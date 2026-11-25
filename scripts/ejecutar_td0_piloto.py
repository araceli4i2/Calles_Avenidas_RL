"""
Script para medir una corrida real de TD(0) en Nivel 1 (30.000 episodios, semilla 0)
y generar las curvas de subopt_v_s0 de Q-Learning, SARSA y Monte Carlo con regresión 20k-30k.
"""

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.td0 import AgenteTD0
from agentes.dp import evaluacion_politica
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones


def ejecutar_td0_nivel1() -> Dict[str, Any]:
    print("=" * 88)
    print("1. MEDIDAS DE TIEMPO REAL: CORRIDA DE TD(0) EN NIVEL 1 (30.000 EPISODIOS)")
    print("=" * 88)

    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
    hash_cfg = cfg.hash_sha256

    # Cargar matrices dispersas para acelerar evaluaciones
    ruta_trans = Path(f"resultados/referencia/{hash_cfg}/transiciones_sparse_{hash_cfg[:12]}.npz")
    if not ruta_trans.is_file():
        ruta_trans = Path(f"resultados/referencia/{hash_cfg}/transiciones_sparse.npz")

    if ruta_trans.is_file():
        data = np.load(ruta_trans)
        ms = []
        rec = []
        for a in range(env.num_acciones):
            mat = sp.csr_matrix(
                (data[f"data_{a}"], data[f"indices_{a}"], data[f"indptr_{a}"]),
                shape=data[f"shape_{a}"],
                dtype=np.float64,
            )
            ms.append(mat)
            rec.append(data[f"r_{a}"])
        env._cached_matrices_sparse = ms
        env._cached_rec_sparse = rec

    # Referencia exacta V^pi para TD(0) codiciosa_simple
    ag_cod = AgenteTD0(env, politica_fija="codiciosa_simple")
    pol_cod = ag_cod.obtener_politica()
    gamma_eval = float(getattr(cfg.hiperparametros, "gamma", 0.95))
    V_ref_td0 = evaluacion_politica(env, pol_cod, gamma=gamma_eval)

    t0 = time.time()
    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo="td0",
        nivel="",
        semilla=0,
        num_episodios=30_000,
        evaluar_cada=500,
        partidas_evaluacion=100,
        ruta_base="resultados/piloto_nivel1",
        V_ref=V_ref_td0,
        pol_ref=None,
        hiperparametros_extra=None,
        frecuencia_checkpoint=500,
        forzar=True,
    )
    t_total = time.time() - t0
    print(f">> TD(0) completado en: {t_total:.2f} s ({t_total/60.0:.2f} min)")
    return {"tiempo_segundos": t_total, "resumen": res}


def generar_figura_y_regresion_subopt():
    print("\n" + "=" * 88)
    print("2. ANÁLISIS DE PENDIENTES Y GENERACIÓN DE FIGURA: subopt_v_s0 (20k - 30k)")
    print("=" * 88)

    base_dir = Path("resultados/piloto_nivel1")
    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    nombres_algo = {
        "qlearning": "Q-Learning",
        "sarsa": "SARSA",
        "montecarlo": "Monte Carlo",
    }
    colores = {
        "qlearning": "#1f77b4",
        "sarsa": "#2ca02c",
        "montecarlo": "#d62728",
    }

    datos = {}
    regresiones = {}

    for algo in algoritmos:
        p_csv = base_dir / algo / "seed0" / "evaluaciones.csv"
        eps = []
        subs = []
        with open(p_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r["subopt_v_s0"]:
                    eps.append(int(r["episodio"]))
                    subs.append(float(r["subopt_v_s0"]))

        datos[algo] = {"eps": np.array(eps), "subs": np.array(subs)}

        # Regresión entre 20.000 y 30.000
        mask_20_30 = (datos[algo]["eps"] >= 20000) & (datos[algo]["eps"] <= 30000)
        x_reg = datos[algo]["eps"][mask_20_30]
        y_reg = datos[algo]["subs"][mask_20_30]

        fit = np.polyfit(x_reg, y_reg, 1)
        slope = fit[0]
        intercept = fit[1]
        slope_1k = slope * 1000.0

        y_pred = np.polyval(fit, x_reg)
        ss_tot = np.sum((y_reg - np.mean(y_reg))**2)
        ss_res = np.sum((y_reg - y_pred)**2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        val_20k = float(y_reg[0])
        val_30k = float(y_reg[-1])
        delta = val_30k - val_20k

        regresiones[algo] = {
            "val_20k": val_20k,
            "val_30k": val_30k,
            "delta_20_30k": delta,
            "slope_por_ep": float(slope),
            "slope_por_1k": float(slope_1k),
            "r2": float(r2),
            "x_reg": x_reg,
            "y_pred": y_pred,
        }

    print(f"{'Algoritmo':<15} | {'Val @ 20k':<12} | {'Val @ 30k':<12} | {'Delta (20-30k)':<15} | {'Pendiente / 1k eps':<20} | {'R^2':<8}")
    print("-" * 92)
    for algo in algoritmos:
        r = regresiones[algo]
        print(
            f"{nombres_algo[algo]:<15} | {r['val_20k']:>10.4f}   | {r['val_30k']:>10.4f}   | "
            f"{r['delta_20_30k']:>+13.4f}  | {r['slope_por_1k']:>+18.4f}  | {r['r2']:>6.4f}"
        )

    # Generar figura
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Gráfico A: Curvas completas (0 - 30.000 episodios)
    for algo in algoritmos:
        ax1.plot(
            datos[algo]["eps"],
            datos[algo]["subs"],
            label=f"{nombres_algo[algo]} (final: {regresiones[algo]['val_30k']:.2f})",
            color=colores[algo],
            linewidth=2.0,
            alpha=0.9,
        )
    ax1.axvline(20000, color="gray", linestyle="--", alpha=0.7, label="Inicio ventana (20k)")
    ax1.axhline(5.0, color="black", linestyle=":", alpha=0.6, label="Umbral subopt = 5.0")
    ax1.set_title("Evolución Completa de Suboptimalidad en s0 (0 - 30.000)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Episodios de Entrenamiento", fontsize=11)
    ax1.set_ylabel(r"$\mathrm{subopt}(s_0) = V^*(s_0) - V^{\pi_{\mathrm{greedy}}}(s_0)$", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    # Gráfico B: Zoom en el tramo final (20.000 - 30.000 episodios) con líneas de tendencia
    for algo in algoritmos:
        r = regresiones[algo]
        mask = (datos[algo]["eps"] >= 20000) & (datos[algo]["eps"] <= 30000)
        ax2.plot(
            datos[algo]["eps"][mask],
            datos[algo]["subs"][mask],
            "o-",
            color=colores[algo],
            linewidth=1.8,
            markersize=4.5,
            alpha=0.75,
            label=f"{nombres_algo[algo]} (datos)",
        )
        ax2.plot(
            r["x_reg"],
            r["y_pred"],
            color=colores[algo],
            linestyle="--",
            linewidth=2.2,
            label=f"Tendencia {nombres_algo[algo]} (m={r['slope_por_1k']:+.3f}/1k)",
        )

    ax2.set_title("Regresión Lineal en Tramo Final (20.000 - 30.000)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Episodios de Entrenamiento", fontsize=11)
    ax2.set_ylabel(r"$\mathrm{subopt}(s_0)$", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    plt.tight_layout()
    ruta_figura = Path("resultados/piloto_nivel1/fig_curvas_subopt_nivel1.png")
    plt.savefig(ruta_figura, bbox_inches="tight")
    plt.close()
    print(f"\nFigura guardada exitosamente en: {ruta_figura}")

    return regresiones


if __name__ == "__main__":
    t_td0 = ejecutar_td0_nivel1()
    regs = generar_figura_y_regresion_subopt()

"""
Script para generar el volcado tabular del Mini-piloto de Nivel 1 (Q-Learning y SARSA):
- Semillas 0, 1, 2 y 3 a 30.000 y a 60.000 episodios.
- subopt final, subopt mínimo y paso medio del primer túnel por corrida (1.000 partidas greedy).
- Tabla comparativa 30k vs 60k por semilla.
- Salida estrictamente tabular sin interpretación en prosa.
"""

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def simular_paso_medio_tunel(env: CallesAvenidasEnv, snap_path: Path, num_partidas: int = 1000) -> float:
    """Evalúa el paso medio del primer uso del túnel en num_partidas deterministas (semillas 0..999)."""
    data = np.load(snap_path)
    q_mat = data["Q"]

    # Extraer política greedy
    pol = np.zeros(env.num_estados, dtype=np.int32)
    for s_i in range(env.num_estados):
        val = env.acciones_validas(s_i)
        if val:
            pol[s_i] = val[int(np.argmax(q_mat[s_i, val]))]

    pasos_tunel = []
    for seed in range(num_partidas):
        s, info = env.reset(seed=seed)
        term, trunc = False, False
        paso = 1  # Convención canónica base 1: paso 1 = primera acción desde s0
        while not (term or trunc):
            s_idx = env.codificar_estado(s)
            a = int(pol[s_idx])
            s_next, r, term, trunc, step_info = env.step(a)
            if step_info.get("habilidad_usada") == "tunel":
                pasos_tunel.append(paso)
                break
            s = s_next
            paso += 1

    return float(np.mean(pasos_tunel)) if pasos_tunel else float("nan")


def procesar_corrida(carpeta: Path, env: CallesAvenidasEnv) -> Dict[str, float]:
    csv_eval = carpeta / "evaluaciones.csv"
    snap_final = carpeta / "snapshots" / "snapshot_epfinal.npz"

    subopts = []
    with open(csv_eval, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["subopt_v_s0"]:
                subopts.append(float(r["subopt_v_s0"]))

    sub_final = subopts[-1] if subopts else float("nan")
    sub_min = min(subopts) if subopts else float("nan")

    paso_tunel = simular_paso_medio_tunel(env, snap_final, num_partidas=1000)

    return {
        "subopt_final": sub_final,
        "subopt_min": sub_min,
        "paso_medio_tunel": paso_tunel,
    }


def main():
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)

    dir_30k = Path("resultados/piloto_nivel1")
    dir_60k = Path("resultados/piloto_nivel1_60k")

    algoritmos = ["qlearning", "sarsa"]
    semillas = [0, 1, 2, 3]

    datos = {}

    for algo in algoritmos:
        for s in semillas:
            c_30 = dir_30k / algo / f"seed{s}"
            c_60 = dir_60k / algo / f"seed{s}"
            res_30 = procesar_corrida(c_30, env)
            res_60 = procesar_corrida(c_60, env)
            datos[(algo, s, 30000)] = res_30
            datos[(algo, s, 60000)] = res_60

    print("====================================================================================================")
    print("TABLA 1: MÉTRICAS INDIVIDUALES POR CORRIDA (NIVEL 1)")
    print("====================================================================================================")
    print(f"{'Algoritmo':<12} | {'Semilla':<7} | {'Episodios':<9} | {'subopt Final':<14} | {'subopt Mínimo':<14} | {'Paso Medio Túnel'}")
    print("-" * 88)
    for algo in algoritmos:
        for s in semillas:
            for n_ep in [30000, 60000]:
                d = datos[(algo, s, n_ep)]
                tun_str = f"{d['paso_medio_tunel']:>16.2f}" if not np.isnan(d['paso_medio_tunel']) else f"{'N/A':>16}"
                print(
                    f"{algo:<12} | {s:>7d} | {n_ep:>9d} | {d['subopt_final']:>14.4f} | "
                    f"{d['subopt_min']:>14.4f} | {tun_str}"
                )
        print("-" * 88)

    print("\n====================================================================================================")
    print("TABLA 2: COMPARATIVA 30K vs 60K POR SEMILLA")
    print("====================================================================================================")
    print(f"{'Algoritmo':<12} | {'Semilla':<7} | {'subopt (30k)':<12} | {'subopt (60k)':<12} | {'Delta subopt':<12} | {'Túnel (30k)':<11} | {'Túnel (60k)'}")
    print("-" * 92)
    for algo in algoritmos:
        for s in semillas:
            d30 = datos[(algo, s, 30000)]
            d60 = datos[(algo, s, 60000)]
            delta_sub = d60["subopt_final"] - d30["subopt_final"]
            t30_str = f"{d30['paso_medio_tunel']:>11.2f}" if not np.isnan(d30['paso_medio_tunel']) else f"{'N/A':>11}"
            t60_str = f"{d60['paso_medio_tunel']:>11.2f}" if not np.isnan(d60['paso_medio_tunel']) else f"{'N/A':>11}"
            print(
                f"{algo:<12} | {s:>7d} | {d30['subopt_final']:>12.4f} | {d60['subopt_final']:>12.4f} | "
                f"{delta_sub:>+12.4f} | {t30_str} | {t60_str}"
            )
        # Fila de media del algoritmo
        mean_sub30 = float(np.mean([datos[(algo, s, 30000)]["subopt_final"] for s in semillas]))
        mean_sub60 = float(np.mean([datos[(algo, s, 60000)]["subopt_final"] for s in semillas]))
        mean_delta = mean_sub60 - mean_sub30
        mean_tun30 = float(np.nanmean([datos[(algo, s, 30000)]["paso_medio_tunel"] for s in semillas]))
        mean_tun60 = float(np.nanmean([datos[(algo, s, 60000)]["paso_medio_tunel"] for s in semillas]))
        mt30_str = f"{mean_tun30:>11.2f}" if not np.isnan(mean_tun30) else f"{'N/A':>11}"
        mt60_str = f"{mean_tun60:>11.2f}" if not np.isnan(mean_tun60) else f"{'N/A':>11}"
        print(f"MEDIA {algo.upper():<6} | {'TODAS':>7} | {mean_sub30:>12.4f} | {mean_sub60:>12.4f} | {mean_delta:>+12.4f} | {mt30_str} | {mt60_str}")
        print("-" * 92)


if __name__ == "__main__":
    main()

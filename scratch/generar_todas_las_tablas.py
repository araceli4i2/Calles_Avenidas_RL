import sys
import os
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def imprimir_tablas_evaluaciones():
    print("=" * 80)
    print("5. TABLAS DE EVALUACIONES.CSV CON SUBOPT_V_S0 Y V_PI_EPS_S0 (NIVEL 0 5X5)")
    print("=" * 80)
    algos = ["qlearning", "sarsa", "montecarlo"]
    for algo in algos:
        for seed in [0, 1]:
            ruta = Path(f"resultados/runner_test_5x5/nivel0/{algo}/seed{seed}/evaluaciones.csv")
            with open(ruta, "r", encoding="utf-8") as f:
                reader = list(csv.reader(f))
            header = reader[0]
            rows = reader[1:]
            print(f"\n--- {algo.upper()} (Semilla {seed}) ---")
            # Imprimir tabla Markdown con columnas clave
            # Columnas: ep, salida, rec_med, diff_v_s0, rmse_v, rmse_pond, norm_inf_v10, subopt_v_s0, v_pi_eps_s0
            print("| " + " | ".join(header) + " |")
            print("| " + " | ".join(["---"] * len(header)) + " |")
            for r in rows:
                print("| " + " | ".join(r) + " |")

if __name__ == "__main__":
    imprimir_tablas_evaluaciones()

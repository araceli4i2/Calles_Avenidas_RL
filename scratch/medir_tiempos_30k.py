import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp, construir_matrices_transicion_sparse
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones

def main():
    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)
    
    # Precomputar matrices sparse
    ms, rec, _ = construir_matrices_transicion_sparse(env)
    env._cached_matrices_sparse = ms
    env._cached_rec_sparse = rec
    
    ref = cargar_referencia_dp(env)
    V_ref = ref["V"]
    pol_ref = ref["politica"]
    
    algoritmos = ["qlearning", "sarsa", "montecarlo", "td0"]
    tiempos = {}
    
    for algo in algoritmos:
        t0 = time.time()
        ejecutar_entrenamiento_con_evaluaciones(
            env=env,
            nombre_algo=algo,
            nivel="bench_tiempos",
            semilla=99,
            num_episodios=30_000,
            evaluar_cada=500,
            partidas_evaluacion=100,
            ruta_base="resultados/piloto",
            V_ref=V_ref,
            pol_ref=pol_ref,
            forzar=True,
        )
        t1 = time.time()
        dt = t1 - t0
        tiempos[algo] = dt
        print(f"TIEMPO_REAL_{algo.upper()}_SEGUNDOS: {dt:.2f}", flush=True)
        print(f"TIEMPO_REAL_{algo.upper()}_MINUTOS: {dt / 60.0:.2f}", flush=True)

    print("--- RESUMEN TIEMPOS INDIVIDUALES (30.000 EP, 1 PROCESO) ---")
    for a, t in tiempos.items():
        print(f"{a}: {t:.2f} s ({t / 60.0:.2f} min)")

if __name__ == "__main__":
    main()

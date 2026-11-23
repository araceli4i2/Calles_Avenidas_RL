"""
Ejecucion no oficial de 10 semillas de Q-Learning y SARSA con epsilon_min = 0.01
para el experimento discriminante de la Fase 6 (suboptimalidad SARSA vs Q-Learning).
Guarda exclusivamente en resultados/extra_eps001/
"""

import sys
import os
import time
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from experimentos.runner import _worker_tarea_entrenamiento

def main():
    ruta_salida = Path("resultados/extra_eps001")
    ruta_salida.mkdir(parents=True, exist_ok=True)
    
    # Cargar referencias DP
    ruta_ref = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")
    V_ref = np.load(ruta_ref / "valores_v.npy")
    pol_ref = np.load(ruta_ref / "politica.npy")
    
    tareas = []
    kwargs_extra = {"epsilon_minimo": 0.01}
    
    # 10 semillas qlearning
    for s in range(10):
        tup = (
            None, # perfil raiz 7x7
            "qlearning",
            "nivel0",
            s,
            30000,
            500,
            100,
            str(ruta_salida),
            V_ref,
            pol_ref,
            kwargs_extra,
            True, # forzar
        )
        tareas.append(tup)
        
    # 10 semillas sarsa
    for s in range(10):
        tup = (
            None, # perfil raiz 7x7
            "sarsa",
            "nivel0",
            s,
            30000,
            500,
            100,
            str(ruta_salida),
            V_ref,
            pol_ref,
            kwargs_extra,
            True, # forzar
        )
        tareas.append(tup)
        
    print(f"Iniciando ejecucion de {len(tareas)} corridas no oficiales (epsilon_min = 0.01) con 9 procesos...")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=9) as pool:
        resultados = pool.map(_worker_tarea_entrenamiento, tareas)
        
    t_tot = time.time() - t0
    print(f"Todas las 20 corridas completadas con exito en {t_tot:.1f} s ({t_tot/60:.2f} min).")
    
    # Reportar resultados
    print("\nResultados comparativos epsilon_min = 0.01:")
    for res in resultados:
        algo = res["algoritmo"]
        s = res["semilla"]
        sub = res["subopt_v_s0_final"]
        t = res["tiempo_segundos"]
        print(f"  {algo} seed {s}: subopt={sub:.4f}, tiempo={t:.1f}s")

if __name__ == "__main__":
    main()

"""
Lanzador oficial de experimentos Nivel 0 (7x7) para los 4 algoritmos oficiales
(qlearning, sarsa, montecarlo, td0) x 10 semillas (0-9) a 30.000 episodios.
Usa 9 procesos en paralelo con estimación de progreso y ETA en tiempo real.
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

# Raíz en path
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp
from experimentos.runner import _worker_tarea_entrenamiento

HASH_OFICIAL_ESPERADO = "3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d"

def main():
    cfg = cargar_config("reglas.yaml", perfil=None)
    hash_actual = cfg.hash_sha256
    print(f"HASH_CANONICO_CONFIG: {hash_actual}", flush=True)
    if hash_actual != HASH_OFICIAL_ESPERADO:
        raise ValueError(f"Hash inesperado: {hash_actual} != {HASH_OFICIAL_ESPERADO}")

    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    if ref is None:
        raise RuntimeError("No se encontró la referencia DP precalculada para el hash oficial")
    V_ref = ref["V"]
    pol_ref = ref["politica"]
    print("Referencia DP cargada exitosamente.", flush=True)

    algoritmos = ["sarsa", "montecarlo", "qlearning", "td0"]
    semillas = list(range(10))
    num_episodios = 30_000
    evaluar_cada = 500
    partidas_eval = 100
    ruta_base = "resultados"
    nivel = "nivel0"

    # Construir lista de tareas (ordenando sarsa primero para mejor balance de carga LPT)
    tareas = []
    for algo in algoritmos:
        for seed in semillas:
            args_tarea = (
                None,           # perfil
                algo,           # nombre_algo
                nivel,          # nivel
                seed,           # semilla
                num_episodios,  # num_episodios
                evaluar_cada,   # evaluar_cada
                partidas_eval,  # partidas_eval
                ruta_base,      # ruta_base
                V_ref,          # V_ref
                pol_ref,        # pol_ref
                None,           # kwargs_extra
                True,           # forzar (ejecución limpia)
            )
            tareas.append((algo, seed, args_tarea))

    total_tareas = len(tareas)
    n_procesos = 9
    print(f"Iniciando ejecucion oficial de {total_tareas} corridas con {n_procesos} procesos paralelos...", flush=True)
    t0_global = time.time()

    # Usar spawn context para Windows
    ctx = mp.get_context("spawn")
    
    # Mapeo de tiempos estimados a priori por algoritmo para calcular ETA ponderado
    pesos_tiempo = {
        "sarsa": 331.0,
        "montecarlo": 167.0,
        "qlearning": 148.0,
        "td0": 34.0,
    }
    trabajo_total_estimado = sum(pesos_tiempo[algo] for algo, _, _ in tareas)
    trabajo_completado = 0.0

    completados = 0
    tiempos_reales = {}

    with ctx.Pool(processes=n_procesos) as pool:
        # Enviar todas las tareas de forma asíncrona
        async_results = []
        for algo, seed, args_tupla in tareas:
            res = pool.apply_async(_worker_tarea_entrenamiento, (args_tupla,))
            async_results.append((algo, seed, res))

        # Esperar a que terminen mientras monitoreamos
        pendientes = list(async_results)
        while pendientes:
            time.sleep(2)
            siguen_pendientes = []
            for algo, seed, res in pendientes:
                if res.ready():
                    t_fin = time.time()
                    completados += 1
                    try:
                        res_val = res.get()
                        t_seg = res_val.get("tiempo_computo_segundos", 0.0)
                    except Exception as e:
                        print(f"ERROR en corrida {algo} seed{seed}: {e}", flush=True)
                        raise

                    tiempos_reales[(algo, seed)] = t_seg
                    trabajo_completado += pesos_tiempo.get(algo, 150.0)

                    t_transcurrido = t_fin - t0_global
                    # Estimación de ETA ponderada por trabajo restante
                    fraccion_trabajo = trabajo_completado / trabajo_total_estimado
                    if fraccion_trabajo > 0.01:
                        t_total_est = t_transcurrido / fraccion_trabajo
                        eta_seg = max(0.0, t_total_est - t_transcurrido)
                    else:
                        eta_seg = 0.0

                    print(
                        f"[{completados:02d}/{total_tareas}] {algo:<10} seed{seed} OK "
                        f"({t_seg:.1f}s) | Transcurrido: {t_transcurrido/60.0:.1f}m | "
                        f"ETA: {eta_seg/60.0:.1f}m",
                        flush=True,
                    )
                else:
                    siguen_pendientes.append((algo, seed, res))
            pendientes = siguen_pendientes

    t_total_global = time.time() - t0_global
    print(f"\n==========================================", flush=True)
    print(f"TODAS LAS {total_tareas} CORRIDAS COMPLETADAS", flush=True)
    print(f"TIEMPO TOTAL REAL: {t_total_global:.2f} s ({t_total_global/60.0:.2f} min)", flush=True)
    print(f"==========================================", flush=True)

if __name__ == "__main__":
    main()

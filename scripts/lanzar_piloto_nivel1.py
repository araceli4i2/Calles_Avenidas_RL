"""
Lanzador del piloto de la Fase 7C para Nivel 1 (Túnel activo, 48.020 estados).
Ejecuta 1 semilla (seed 0) x 3 algoritmos (qlearning, sarsa, montecarlo) a 30.000 episodios,
con hiperparámetros oficiales congelados:
- alpha = 0.1
- epsilon_decay = 'exponencial_40pct' (Calendario B)
- mc.paso = 'promedio' (1/N)
- evaluación cada 500 episodios (100 partidas con epsilon=0)
- referencia DP: hash 2348b260c7ea2a9b5ac8b97826ff65e37918fffb5db0b1976ce46f9b85c6e61b
- destino: resultados/piloto_nivel1/
"""

import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones

HASH_NIVEL1_ESPERADO = "2348b260c7ea2a9b5ac8b97826ff65e37918fffb5db0b1976ce46f9b85c6e61b"


def _worker_piloto(args_tupla):
    nombre_algo, semilla, num_episodios, evaluar_cada, partidas_eval, ruta_base, forzar = args_tupla
    
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)

    # Cargar matrices dispersas cacheadas para acelerar evaluaciones analíticas
    hash_cfg = cfg.hash_sha256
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

    # Cargar referencias DP
    ref_dir = Path("resultados/referencia") / hash_cfg
    V_ref = np.load(ref_dir / "valores_v.npy")
    pol_ref = np.load(ref_dir / "politica.npy")

    # Los hiperparámetros congelados ya están definidos en reglas.yaml para nivel1
    kwargs_extra = None

    t0 = time.time()
    print(f"[{nombre_algo.upper()}] Iniciando corrida (semilla {semilla}, {num_episodios:,} episodios)...", flush=True)

    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=nombre_algo,
        nivel="",  # Dejar nivel vacío para que la ruta sea ruta_base / algo / seed0
        semilla=semilla,
        num_episodios=num_episodios,
        evaluar_cada=evaluar_cada,
        partidas_evaluacion=partidas_eval,
        ruta_base=ruta_base,
        V_ref=V_ref,
        pol_ref=pol_ref,
        hiperparametros_extra=kwargs_extra,
        frecuencia_checkpoint=500,
        forzar=forzar,
    )
    t_total = time.time() - t0
    print(f"[{nombre_algo.upper()}] Finalizado con éxito en {t_total:.1f} s ({t_total/60.0:.2f} min).", flush=True)
    return nombre_algo, t_total, res


def main():
    print("=" * 88, flush=True)
    print("      FASE 7C: PILOTO DE NIVEL 1 (TÚNEL ACTIVO) - 30.000 EPISODIOS", flush=True)
    print("=" * 88, flush=True)

    # 1. Verificación de hash canónico de Nivel 1
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    hash_actual = cfg.hash_sha256
    print(f"Hash Nivel 1 Config: {hash_actual}", flush=True)
    if hash_actual != HASH_NIVEL1_ESPERADO:
        raise ValueError(f"Hash de Nivel 1 no coincide: {hash_actual} != {HASH_NIVEL1_ESPERADO}")

    ref_dir = Path("resultados/referencia") / hash_actual
    if not (ref_dir / "valores_v.npy").is_file():
        raise FileNotFoundError(f"No se encontró la referencia DP en {ref_dir}")
    print(f"Referencia DP verificada en: {ref_dir}", flush=True)

    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    semilla = 0
    num_episodios = 30_000
    evaluar_cada = 500
    partidas_eval = 100
    ruta_base = "resultados/piloto_nivel1"
    forzar = True  # Ejecución limpia del piloto

    tareas = [
        (algo, semilla, num_episodios, evaluar_cada, partidas_eval, ruta_base, forzar)
        for algo in algoritmos
    ]

    n_procesos = min(3, mp.cpu_count())
    print(f"\nLanzando {len(tareas)} corridas concurrentes con {n_procesos} procesos paralelos...", flush=True)
    t0_global = time.time()

    ctx = mp.get_context("spawn")
    tiempos = {}

    with ctx.Pool(processes=n_procesos) as pool:
        async_results = [
            (algo, pool.apply_async(_worker_piloto, (t,)))
            for algo, t in zip(algoritmos, tareas)
        ]

        for algo, async_res in async_results:
            nombre_algo, t_seg, res = async_res.get()
            tiempos[nombre_algo] = t_seg

    t_total_global = time.time() - t0_global
    print("\n" + "=" * 88, flush=True)
    print(f"PILOTO DE NIVEL 1 COMPLETADO EXITOSAMENTE", flush=True)
    print(f"Tiempo total transcurrido: {t_total_global:.2f} s ({t_total_global/60.0:.2f} min)", flush=True)
    for algo in algoritmos:
        print(f"  - {algo:<12}: {tiempos[algo]:.1f} s ({tiempos[algo]/60.0:.2f} min)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

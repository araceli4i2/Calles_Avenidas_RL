"""
Script para ejecutar el piloto de 60.000 episodios en Nivel 1 (piloto aparte: resultados/piloto_nivel1_60k/)
para los algoritmos cuya pendiente entre 20.000 y 30.000 no fue ~0 (SARSA y Q-Learning).
Permite comparar de forma rigurosa la convergencia a 60k vs 30k.
"""

import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones


def _worker_60k(args_tupla):
    algo, semilla, num_episodios, evaluar_cada, partidas_eval, ruta_base, forzar = args_tupla
    
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
    hash_cfg = cfg.hash_sha256

    # Cargar matrices dispersas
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

    ref_dir = Path("resultados/referencia") / hash_cfg
    V_ref = np.load(ref_dir / "valores_v.npy")
    pol_ref = np.load(ref_dir / "politica.npy")

    t0 = time.time()
    print(f"[{algo.upper()} 60K] Iniciando corrida (semilla {semilla}, {num_episodios:,} episodios)...", flush=True)

    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=algo,
        nivel="",
        semilla=semilla,
        num_episodios=num_episodios,
        evaluar_cada=evaluar_cada,
        partidas_evaluacion=partidas_eval,
        ruta_base=ruta_base,
        V_ref=V_ref,
        pol_ref=pol_ref,
        hiperparametros_extra=None,
        frecuencia_checkpoint=500,
        forzar=forzar,
    )
    t_total = time.time() - t0
    print(f"[{algo.upper()} 60K] Finalizado en {t_total:.1f} s ({t_total/60.0:.2f} min).", flush=True)
    return algo, t_total, res


def main():
    print("=" * 88, flush=True)
    print("PILOTO APARTE A 60.000 EPISODIOS EN NIVEL 1 (SARSA Y Q-LEARNING)", flush=True)
    print("=" * 88, flush=True)

    algoritmos = ["sarsa", "qlearning"]
    semilla = 0
    num_episodios = 60_000
    evaluar_cada = 500
    partidas_eval = 100
    ruta_base = "resultados/piloto_nivel1_60k"
    forzar = True

    tareas = [
        (algo, semilla, num_episodios, evaluar_cada, partidas_eval, ruta_base, forzar)
        for algo in algoritmos
    ]

    ctx = mp.get_context("spawn")
    t0_global = time.time()

    with ctx.Pool(processes=2) as pool:
        async_results = [
            (algo, pool.apply_async(_worker_60k, (t,)))
            for algo, t in zip(algoritmos, tareas)
        ]

        tiempos = {}
        for algo, async_res in async_results:
            nombre_algo, t_seg, res = async_res.get()
            tiempos[nombre_algo] = t_seg

    t_total_global = time.time() - t0_global
    print("\n" + "=" * 88, flush=True)
    print(f"PILOTO DE 60.000 EPISODIOS COMPLETADO", flush=True)
    print(f"Tiempo total: {t_total_global:.1f} s ({t_total_global/60.0:.2f} min)", flush=True)
    for algo in algoritmos:
        print(f"  - {algo:<12}: {tiempos[algo]:.1f} s ({tiempos[algo]/60.0:.2f} min)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

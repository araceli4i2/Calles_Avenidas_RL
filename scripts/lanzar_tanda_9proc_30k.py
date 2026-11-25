"""
Script para medir una tanda real de 9 corridas simultáneas de Nivel 1 (30.000 episodios)
usando multiprocessing con 9 procesos (spawn).
Ejecuta:
- Q-Learning seeds 1, 2, 3
- SARSA seeds 1, 2, 3
- Monte Carlo seeds 1, 2, 3
Guarda resultados en resultados/piloto_nivel1/ y mide el tiempo exacto de la tanda.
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


def _worker_tarea(args_tupla):
    algo, seed, num_episodios, evaluar_cada, partidas_eval, ruta_base = args_tupla
    
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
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

    ref_dir = Path("resultados/referencia") / hash_cfg
    V_ref = np.load(ref_dir / "valores_v.npy")
    pol_ref = np.load(ref_dir / "politica.npy")

    t0 = time.time()
    print(f"[{algo.upper()} seed{seed}] Iniciando en proceso PID {mp.current_process().pid}...", flush=True)

    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=algo,
        nivel="",
        semilla=seed,
        num_episodios=num_episodios,
        evaluar_cada=evaluar_cada,
        partidas_evaluacion=partidas_eval,
        ruta_base=ruta_base,
        V_ref=V_ref,
        pol_ref=pol_ref,
        hiperparametros_extra=None,
        frecuencia_checkpoint=500,
        forzar=True,
    )
    t_total = time.time() - t0
    print(f"[{algo.upper()} seed{seed}] Completado en {t_total:.1f} s ({t_total/60.0:.2f} min).", flush=True)
    return algo, seed, t_total, res


def main():
    print("=" * 88, flush=True)
    print("TANDA REAL DE 9 CORRIDAS SIMULTÁNEAS EN NIVEL 1 (30.000 EPISODIOS, 9 PROCESOS)", flush=True)
    print("=" * 88, flush=True)

    algos_seeds = [
        ("qlearning", 1), ("qlearning", 2), ("qlearning", 3),
        ("sarsa", 1), ("sarsa", 2), ("sarsa", 3),
        ("montecarlo", 1), ("montecarlo", 2), ("montecarlo", 3),
    ]

    num_episodios = 30_000
    evaluar_cada = 500
    partidas_eval = 100
    ruta_base = "resultados/piloto_nivel1"

    tareas = [
        (algo, seed, num_episodios, evaluar_cada, partidas_eval, ruta_base)
        for algo, seed in algos_seeds
    ]

    ctx = mp.get_context("spawn")
    t0_global = time.time()
    n_proc = 9
    print(f"Lanzando {len(tareas)} tareas simultáneas en {n_proc} procesos...", flush=True)

    with ctx.Pool(processes=n_proc) as pool:
        async_results = [
            (algo, seed, pool.apply_async(_worker_tarea, (t,)))
            for (algo, seed), t in zip(algos_seeds, tareas)
        ]

        tiempos = {}
        for algo, seed, async_res in async_results:
            nombre_algo, s_num, t_seg, res = async_res.get()
            tiempos[(nombre_algo, s_num)] = t_seg

    t_total_global = time.time() - t0_global
    print("\n" + "=" * 88, flush=True)
    print(f"TANDA DE 9 CORRIDAS COMPLETADA EXITOSAMENTE", flush=True)
    print(f"Tiempo Total Real (Makespan de 9 procesos): {t_total_global:.2f} s ({t_total_global/60.0:.2f} min)", flush=True)
    print(f"Tiempos individuales:")
    for (algo, s), t_s in tiempos.items():
        print(f"  - {algo:<12} seed{s}: {t_s:6.1f} s ({t_s/60.0:4.2f} min)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

"""
Lanzador oficial para Nivel 1 a 60.000 episodios:
- 4 algoritmos: qlearning, sarsa, montecarlo, td0
- 10 semillas: 0 a 9 (40 corridas en total)
- 9 procesos concurrentes con seguimiento de progreso y ETA en tiempo real
- Destino: resultados/nivel1/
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


def _worker_nivel1(args_tupla):
    algo, seed, num_episodios, evaluar_cada, partidas_eval, ruta_base, nivel, tag = args_tupla
    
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
    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=algo,
        nivel=nivel,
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
        tag=tag,
    )
    t_total = time.time() - t0
    return algo, seed, t_total, res


def main():
    print("=" * 96, flush=True)
    print("LOTE OFICIAL NIVEL 1 A 60.000 EPISODIOS (40 CORRIDAS, 9 PROCESOS)", flush=True)
    print("=" * 96, flush=True)

    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    print(f"Hash canónico de reglas: {cfg.hash_sha256}", flush=True)

    algoritmos = ["qlearning", "sarsa", "montecarlo", "td0"]
    semillas = list(range(10))
    num_episodios = 60_000
    evaluar_cada = 500
    partidas_eval = 100
    ruta_base = "resultados"
    nivel = "nivel1"
    tag = "oficial-v4"
    n_proc = 9

    tareas = [
        (algo, seed, num_episodios, evaluar_cada, partidas_eval, ruta_base, nivel, tag)
        for algo in algoritmos
        for seed in semillas
    ]
    total_tareas = len(tareas)
    print(f"Total de tareas a ejecutar: {total_tareas} ({len(algoritmos)} algoritmos x {len(semillas)} semillas)", flush=True)
    print(f"Pool de procesos concurrentes: {n_proc}", flush=True)
    print("=" * 96, flush=True)

    ctx = mp.get_context("spawn")
    t0_global = time.time()

    with ctx.Pool(processes=n_proc) as pool:
        # Usamos imap_unordered para recibir tareas a medida que concluyen y reportar progreso/ETA
        resultados_iter = pool.imap_unordered(_worker_nivel1, tareas)
        
        completadas = 0
        tiempos = {}
        for algo, seed, t_s, res in resultados_iter:
            completadas += 1
            tiempos[(algo, seed)] = t_s
            t_transcurrido = time.time() - t0_global
            
            # Estimación de tiempo restante (ETA) considerando concurrencia de n_proc
            tareas_restantes = total_tareas - completadas
            t_medio_corrida = t_transcurrido / completadas
            # Con n_proc procesos, las tareas restantes se procesan a tasa efectiva n_proc / t_medio
            t_eta = (tareas_restantes / min(n_proc, max(1, tareas_restantes))) * (sum(tiempos.values()) / completadas)
            
            pct = (completadas / total_tareas) * 100.0
            print(
                f"[{completadas:02d}/{total_tareas:02d} - {pct:5.1f}%] "
                f"{algo.upper():<10} seed{seed:<2d} | "
                f"T_corrida: {t_s:6.1f} s ({t_s/60.0:4.2f} min) | "
                f"Transcurrido: {t_transcurrido/60.0:5.2f} min | "
                f"ETA restante: {t_eta/60.0:5.2f} min",
                flush=True,
            )

    t_total_global = time.time() - t0_global
    print("=" * 96, flush=True)
    print(f"LOTE OFICIAL NIVEL 1 COMPLETADO EXITOSAMENTE", flush=True)
    print(f"Makespan total real: {t_total_global:.2f} s ({t_total_global/60.0:.2f} min / {t_total_global/3600.0:.2f} h)", flush=True)
    print(f"Suma de tiempos de CPU: {sum(tiempos.values()):.2f} s ({sum(tiempos.values())/60.0:.2f} min)", flush=True)
    print(f"Speedup concurrente efectivo: {sum(tiempos.values()) / t_total_global:.2f}x sobre 9 procesos", flush=True)
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()

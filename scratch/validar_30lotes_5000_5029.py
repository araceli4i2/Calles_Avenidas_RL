import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import multiprocessing as mp
import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp

def _simular_lote(args):
    semilla_lote, num_partidas = args
    cfg = cargar_config("reglas.yaml", perfil=None)
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    pol_opt = ref["politica"]
    gamma = float(cfg.hiperparametros.gamma)
    
    rng = np.random.default_rng(semilla_lote)
    retornos = np.empty(num_partidas, dtype=np.float64)
    
    for i in range(num_partidas):
        s_ep = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=s_ep)
        term, trunc = False, False
        g = 0.0
        descuento = 1.0
        while not (term or trunc):
            s_idx = env.codificar_estado(obs)
            a = int(pol_opt[s_idx])
            obs, r, term, trunc, _ = env.step(a)
            g += descuento * r
            descuento *= gamma
        retornos[i] = g
        
    media = float(np.mean(retornos))
    var = float(np.var(retornos, ddof=1))
    se = float(np.sqrt(var / num_partidas))
    return semilla_lote, media, var, se, retornos

def main():
    cfg = cargar_config("reglas.yaml", perfil=None)
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_s0 = float(ref["V"][s0_idx])
    
    semillas = list(range(5000, 5030))
    num_partidas = 10_000
    tareas = [(s, num_partidas) for s in semillas]
    
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(10, os.cpu_count() or 4)) as pool:
        resultados = pool.map(_simular_lote, tareas)
        
    resultados.sort(key=lambda x: x[0])
    
    print(f"HASH_CONFIG: {cfg.hash_sha256}")
    print(f"V_star_s0: {v_s0:.6f}")
    print("lote,semilla,media,se,z,ic95_inf,ic95_sup,fuera_95")
    
    z_lista = []
    fuera_count = 0
    todos_retornos = []
    
    for idx, (sem, media, var, se, rets) in enumerate(resultados):
        z = (media - v_s0) / se
        z_lista.append(z)
        ic_inf = media - 1.96 * se
        ic_sup = media + 1.96 * se
        fuera = abs(z) > 1.96
        if fuera:
            fuera_count += 1
        todos_retornos.append(rets)
        print(f"{idx+1},{sem},{media:.6f},{se:.6f},{z:+.4f},{ic_inf:.6f},{ic_sup:.6f},{fuera}")
        
    # Guardar en resultados/validacion_V0_5000_5029.csv
    import csv
    ruta_csv = Path("resultados/validacion_V0_5000_5029.csv")
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lote", "semilla", "media", "se", "z"])
        for idx, (sem, media, var, se, rets) in enumerate(resultados):
            z = (media - v_s0) / se
            writer.writerow([idx + 1, sem, f"{media:.6f}", f"{se:.6f}", f"{z:+.4f}"])
        
    todos_retornos = np.concatenate(todos_retornos)
    media_comb = float(np.mean(todos_retornos))
    se_comb = float(np.std(todos_retornos, ddof=1) / np.sqrt(len(todos_retornos)))
    ci_comb = (media_comb - 1.96 * se_comb, media_comb + 1.96 * se_comb)
    z_comb = (media_comb - v_s0) / se_comb
    
    print("--- RESUMEN COMBINADO ---")
    print(f"num_lotes: {len(semillas)}")
    print(f"partidas_por_lote: {num_partidas}")
    print(f"total_partidas: {len(todos_retornos)}")
    print(f"media_z: {float(np.mean(z_lista)):+.4f}")
    print(f"desv_z: {float(np.std(z_lista, ddof=1)):.4f}")
    print(f"lotes_fuera_ic95: {fuera_count}")
    print(f"media_combinada: {media_comb:.6f}")
    print(f"se_combinado: {se_comb:.6f}")
    print(f"ic95_combinado_inf: {ci_comb[0]:.6f}")
    print(f"ic95_combinado_sup: {ci_comb[1]:.6f}")
    print(f"z_combinado: {z_comb:+.4f}")
    print(f"v_s0_en_ic95_combinado: {ci_comb[0] <= v_s0 <= ci_comb[1]}")

if __name__ == "__main__":
    main()

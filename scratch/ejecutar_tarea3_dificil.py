import os
import sys
import time
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import iteracion_valor, guardar_referencia_dp, simular_politica as dp_simular_politica
from probar_palancas import precalcular_distancias_salida, politica_bfs_con_giro_opt

def simular_politica_lote(args):
    tipo_pol, semilla, num_partidas, pol_array = args
    cfg = cargar_config("reglas.yaml", perfil="nivel0_dificil")
    env = CallesAvenidasEnv(config=cfg)
    gamma = float(cfg.hiperparametros.gamma)
    rng = np.random.default_rng(semilla)
    
    dist_a, dist_b = precalcular_distancias_salida(env)
    
    salidas = 0
    capturas = 0
    tiempos = 0
    retornos = np.empty(num_partidas, dtype=np.float64)
    
    for i in range(num_partidas):
        s_ep = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=s_ep)
        term, trunc = False, False
        g = 0.0
        descuento = 1.0
        
        while not (term or trunc):
            if tipo_pol == "aleatoria":
                val = env.acciones_validas(obs)
                a = int(rng.choice(val))
            elif tipo_pol == "bfs_con_giro":
                a = politica_bfs_con_giro_opt(env, obs, dist_a, dist_b)
            elif tipo_pol == "optima":
                s_idx = env.codificar_estado(obs)
                a = int(pol_array[s_idx])
            else:
                a = 0
                
            obs, r, term, trunc, info = env.step(a)
            g += descuento * r
            descuento *= gamma
            
        tipo = info.get("tipo_de_fin", "")
        if tipo == "salida":
            salidas += 1
        elif tipo == "captura":
            capturas += 1
        else:
            tiempos += 1
        retornos[i] = g
        
    media_g = float(np.mean(retornos))
    var_g = float(np.var(retornos, ddof=1))
    se_g = float(np.sqrt(var_g / num_partidas))
    return semilla, salidas, capturas, tiempos, media_g, var_g, se_g, retornos

def main():
    cfg = cargar_config("reglas.yaml", perfil="nivel0_dificil")
    env = CallesAvenidasEnv(config=cfg)
    hash_dificil = env.config.hash_sha256
    print("HASH_NIVEL0_DIFICIL:", hash_dificil)
    print("GATO_PROB_ALEATORIO:", cfg.gato.prob_movimiento_aleatorio)
    
    # 1. Calibracion de politicas manuales (10.000 partidas cada una)
    print("--- 1. CALIBRACION POLITICAS MANUALES (10.000 PARTIDAS) ---")
    _, sal_aleat, cap_aleat, t_aleat, _, _, _, _ = simular_politica_lote(("aleatoria", 5001, 10_000, None))
    tasa_sal_aleat = (sal_aleat / 10_000) * 100.0
    tasa_cap_aleat = (cap_aleat / 10_000) * 100.0
    tasa_t_aleat = (t_aleat / 10_000) * 100.0
    print(f"aleatoria,partidas:10000,salida_pct:{tasa_sal_aleat:.2f},captura_pct:{tasa_cap_aleat:.2f},tiempo_pct:{tasa_t_aleat:.2f}")
    
    _, sal_bfs, cap_bfs, t_bfs, _, _, _, _ = simular_politica_lote(("bfs_con_giro", 5002, 10_000, None))
    tasa_sal_bfs = (sal_bfs / 10_000) * 100.0
    tasa_cap_bfs = (cap_bfs / 10_000) * 100.0
    tasa_t_bfs = (t_bfs / 10_000) * 100.0
    print(f"bfs_con_giro,partidas:10000,salida_pct:{tasa_sal_bfs:.2f},captura_pct:{tasa_cap_bfs:.2f},tiempo_pct:{tasa_t_bfs:.2f}")
    
    # 2. Recalcular DP
    print("--- 2. PROGRAMACION DINAMICA (ITERACION DE VALOR) ---")
    t0_dp = time.time()
    V_opt, Q_opt, pol_opt, deltas = iteracion_valor(env, gamma=float(cfg.hiperparametros.gamma), tol=1e-6)
    t1_dp = time.time()
    tiempo_dp = t1_dp - t0_dp
    
    # Simular 1000 partidas rapidas para metadatos DP
    sim_met = dp_simular_politica(env, pol_opt, num_partidas=1000, semilla=42)
    guardar_referencia_dp(
        env=env,
        V_opt=V_opt,
        Q_opt=Q_opt,
        politica_opt=pol_opt,
        historial_deltas=deltas,
        tiempo_segundos=tiempo_dp,
        metricas_sim=sim_met,
    )
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_star_s0 = float(V_opt[s0_idx])
    print(f"V_star_s0: {v_star_s0:.6f}")
    print(f"iteraciones_convergencia: {len(deltas)}")
    print(f"tiempo_dp_segundos: {tiempo_dp:.2f}")
    
    # 3. Validacion con 10 lotes de 10.000 partidas (semillas 4000 a 4009)
    print("--- 3. VALIDACION 10 LOTES DE 10.000 PARTIDAS CON PI* ---")
    semillas = list(range(4000, 4010))
    tareas = [("optima", s, 10_000, pol_opt) for s in semillas]
    
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(10, os.cpu_count() or 4)) as pool:
        resultados = pool.map(simular_politica_lote, tareas)
        
    resultados.sort(key=lambda x: x[0])
    
    print("lote,semilla,media,se,z,ic95_inf,ic95_sup,fuera_95,salidas,capturas,tiempos")
    z_lista = []
    fuera_count = 0
    todos_retornos = []
    total_capturas_pi = 0
    total_partidas_pi = 0
    
    for idx, (sem, sal, cap, tmp, media, var, se, rets) in enumerate(resultados):
        z = (media - v_star_s0) / se
        z_lista.append(z)
        ic_inf = media - 1.96 * se
        ic_sup = media + 1.96 * se
        fuera = abs(z) > 1.96
        if fuera:
            fuera_count += 1
        todos_retornos.append(rets)
        total_capturas_pi += cap
        total_partidas_pi += len(rets)
        print(f"{idx+1},{sem},{media:.6f},{se:.6f},{z:+.4f},{ic_inf:.6f},{ic_sup:.6f},{fuera},{sal},{cap},{tmp}")
        
    todos_retornos = np.concatenate(todos_retornos)
    media_comb = float(np.mean(todos_retornos))
    se_comb = float(np.std(todos_retornos, ddof=1) / np.sqrt(len(todos_retornos)))
    ci_comb = (media_comb - 1.96 * se_comb, media_comb + 1.96 * se_comb)
    z_comb = (media_comb - v_star_s0) / se_comb
    tasa_captura_pi = (total_capturas_pi / total_partidas_pi) * 100.0
    
    print("--- RESUMEN COMBINADO 100.000 PARTIDAS PI* ---")
    print(f"num_lotes: {len(semillas)}")
    print(f"total_partidas: {total_partidas_pi}")
    print(f"media_z: {float(np.mean(z_lista)):+.4f}")
    print(f"desv_z: {float(np.std(z_lista, ddof=1)):.4f}")
    print(f"lotes_fuera_ic95: {fuera_count}")
    print(f"media_combinada: {media_comb:.6f}")
    print(f"se_combinado: {se_comb:.6f}")
    print(f"ic95_combinado_inf: {ci_comb[0]:.6f}")
    print(f"ic95_combinado_sup: {ci_comb[1]:.6f}")
    print(f"z_combinado: {z_comb:+.4f}")
    print(f"v_star_s0_en_ic95: {ci_comb[0] <= v_star_s0 <= ci_comb[1]}")
    print(f"tasa_captura_pi_pct: {tasa_captura_pi:.2f}")

if __name__ == "__main__":
    main()

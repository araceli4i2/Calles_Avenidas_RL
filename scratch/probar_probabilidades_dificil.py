import os
import sys
import copy
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import iteracion_valor
from probar_palancas import precalcular_distancias_salida, politica_bfs_con_giro_opt

def simular_10k(args):
    tipo_pol, p_val, sem, num_partidas, pol_array = args
    cfg = cargar_config("reglas.yaml")
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.gato.prob_movimiento_aleatorio = float(p_val)
    env = CallesAvenidasEnv(config=cfg_copy)
    rng = np.random.default_rng(sem)
    
    dist_a, dist_b = precalcular_distancias_salida(env)
    salidas = 0
    capturas = 0
    tiempos = 0
    
    for _ in range(num_partidas):
        s_ep = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=s_ep)
        term, trunc = False, False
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
            
        tipo = info.get("tipo_de_fin", "")
        if tipo == "salida":
            salidas += 1
        elif tipo == "captura":
            capturas += 1
        else:
            tiempos += 1
            
    return (tipo_pol, p_val, salidas, capturas, tiempos)

def evaluar_p(p_val):
    cfg = cargar_config("reglas.yaml")
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.gato.prob_movimiento_aleatorio = float(p_val)
    env = CallesAvenidasEnv(config=cfg_copy)
    
    # 1. DP
    V_opt, Q_opt, pol_opt, deltas = iteracion_valor(env, gamma=float(cfg_copy.hiperparametros.gamma), tol=1e-6)
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_star_s0 = float(V_opt[s0_idx])
    
    # 2. Simulaciones
    ctx = mp.get_context("spawn")
    tareas = [
        ("aleatoria", p_val, 6001, 10_000, None),
        ("bfs_con_giro", p_val, 6002, 10_000, None),
        ("optima", p_val, 6003, 10_000, pol_opt),
    ]
    with ctx.Pool(processes=3) as pool:
        res = pool.map(simular_10k, tareas)
        
    d_res = {r[0]: (r[2], r[3], r[4]) for r in res}
    sal_aleat = d_res["aleatoria"][0] / 100.0
    sal_bfs = d_res["bfs_con_giro"][0] / 100.0
    cap_opt = d_res["optima"][1] / 100.0
    
    return {
        "p": p_val,
        "salida_aleat": sal_aleat,
        "salida_bfs": sal_bfs,
        "v_star_s0": v_star_s0,
        "captura_pi": cap_opt,
    }

def main():
    p_candidatos = [0.30, 0.20, 0.15, 0.10]
    print("p_gato,salida_aleat_pct,salida_bfs_pct,v_star_s0,captura_pi_pct,cumple_aleat_1_15,cumple_condicion_dificil")
    for p in p_candidatos:
        res = evaluar_p(p)
        cumple_aleat = (1.0 <= res["salida_aleat"] <= 15.0)
        cumple_dif = (res["captura_pi"] > 1.0 or res["v_star_s0"] < 33.0)
        print(f"{res['p']:.2f},{res['salida_aleat']:.2f},{res['salida_bfs']:.2f},{res['v_star_s0']:.6f},{res['captura_pi']:.2f},{cumple_aleat},{cumple_dif}")

if __name__ == "__main__":
    main()

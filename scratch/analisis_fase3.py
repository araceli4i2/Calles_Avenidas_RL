"""
Script para realizar los análisis detallados requeridos en la revisión de la Fase 3:
1. V*(s0) vs Recompensa Descontada (10,000 partidas, IC 95%).
2. Desglose paso a paso de una partida con pi* en 7x7.
3. Evaluación con 10,000 partidas x 3 semillas (42, 43, 44) para pi*, BFS con giro y aleatoria.
4. Análisis de estados donde pi* gira y donde no gira (Mapas A/B, cooldown = 0 vs > 0).
"""

import sys
from pathlib import Path

# Asegurar raíz del proyecto en sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from typing import Dict, List, Tuple, Any

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
from agentes.dp import iteracion_valor, cargar_referencia_dp
from agentes.politicas_referencia import PoliticaBFSConGiro


def tarea_1_v_estrella_vs_descontado(env: CallesAvenidasEnv, pi_opt: np.ndarray, V_opt: np.ndarray, num_partidas: int = 10000, semilla: int = 42):
    print("=" * 80)
    print("TAREA 1: V*(ESTADO INICIAL) VS RECOMPENSA DESCONTADA MEDIA")
    print("=" * 80)
    
    s0_obj = env._crear_estado_inicial()
    s0 = env.codificar_estado(s0_obj)
    v_s0 = float(V_opt[s0])
    
    gamma = float(env.config.hiperparametros.gamma)
    rng = np.random.default_rng(semilla)
    
    retornos_descontados = []
    retornos_sin_descontar = []
    longitudes = []
    
    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 100_000_000))
        obs, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        g_desc = 0.0
        g_raw = 0.0
        t = 0
        while not (terminado or truncado):
            s_idx = env.codificar_estado(obs)
            a = int(pi_opt[s_idx])
            obs, r, terminado, truncado, info = env.step(a)
            g_desc += (gamma ** t) * r
            g_raw += r
            t += 1
        retornos_descontados.append(g_desc)
        retornos_sin_descontar.append(g_raw)
        longitudes.append(t)
        
    retornos_desc = np.array(retornos_descontados, dtype=np.float64)
    media_desc = float(np.mean(retornos_desc))
    std_desc = float(np.std(retornos_desc, ddof=1))
    sem_desc = std_desc / np.sqrt(num_partidas)
    ic_95_inf = media_desc - 1.95996 * sem_desc
    ic_95_sup = media_desc + 1.95996 * sem_desc
    
    media_raw = float(np.mean(retornos_sin_descontar))
    std_raw = float(np.std(retornos_sin_descontar, ddof=1))
    
    print(f"Estado inicial s0: {s0_obj} (índice: {s0})")
    print(f"V*(s0) analítico de Bellman: {v_s0:.6f}")
    print(f"Recompensa DESCONTADA media (N={num_partidas}): {media_desc:.6f} +/- {1.96*sem_desc:.6f}")
    print(f"IC 95% empírico: [{ic_95_inf:.6f}, {ic_95_sup:.6f}]")
    print(f"¿V*(s0) cae dentro del IC 95%?: {ic_95_inf <= v_s0 <= ic_95_sup} (|Diff| = {abs(v_s0 - media_desc):.6f})")
    print(f"Recompensa SIN DESCONTAR media: {media_raw:.4f} +/- {std_raw:.4f}")
    print(f"Longitud media de episodios: {np.mean(longitudes):.2f} pasos")
    print()
    return {
        "v_s0": v_s0,
        "media_desc": media_desc,
        "sem_desc": sem_desc,
        "ic_95_inf": ic_95_inf,
        "ic_95_sup": ic_95_sup,
        "media_raw": media_raw,
    }


def tarea_2_desglose_partida(env: CallesAvenidasEnv, pi_opt: np.ndarray, semilla: int = 42):
    print("=" * 80)
    print("TAREA 2: DESGLOSE PASO A PASO DE UNA PARTIDA CON PI* EN 7X7")
    print("=" * 80)
    
    obs, info = env.reset(seed=semilla)
    nombres_accion = {0: "Arriba", 1: "Abajo", 2: "Izquierda", 3: "Derecha", 4: "Girar"}
    gamma = float(env.config.hiperparametros.gamma)
    
    paso = 0
    g_raw = 0.0
    g_desc = 0.0
    filas = []
    
    while True:
        paso += 1
        s_idx = env.codificar_estado(obs)
        a = int(pi_opt[s_idx])
        
        pos_r_prev = obs.pos_raton
        pos_g_prev = obs.pos_gato
        mapa_prev = "A" if obs.mapa == 0 else "B"
        cd_prev = obs.cooldown_restante
        
        obs, r, term, trunc, info = env.step(a)
        g_raw += r
        g_desc += (gamma ** (paso - 1)) * r
        
        mapa_post = "A" if obs.mapa == 0 else "B"
        filas.append({
            "paso": paso,
            "raton_mov": f"{pos_r_prev} -> {obs.pos_raton}",
            "gato_mov": f"{pos_g_prev} -> {obs.pos_gato}",
            "mapa": f"{mapa_prev}->{mapa_post}" if a == 4 else mapa_prev,
            "cd": cd_prev,
            "accion": f"{nombres_accion[a]} ({a})",
            "r": r,
            "choque": info["choque"],
            "g_raw": g_raw,
            "g_desc": g_desc,
        })
        if term or trunc:
            tipo_fin = info["tipo_de_fin"]
            break
            
    print(f"| Paso | Ratón (Posición) | Gato (Posición) | Mapa | Cooldown | Acción | Recompensa | Choque | R Acum (Sin Desc) | R Acum (Desc) |")
    print(f"| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for f in filas:
        print(f"| {f['paso']} | {f['raton_mov']} | {f['gato_mov']} | {f['mapa']} | {f['cd']} | {f['accion']} | {f['r']:+.1f} | {f['choque']} | {f['g_raw']:+.1f} | {f['g_desc']:.4f} |")
    print(f"\nFin de la partida: {tipo_fin}. Pasos totales: {paso}.")
    print(f"Retorno final SIN DESCONTAR: {g_raw:+.1f}")
    print(f"Retorno final DESCONTADO: {g_desc:.4f}")
    print()
    return filas


def tarea_3_evaluacion_10k_semillas(env: CallesAvenidasEnv, pi_opt: np.ndarray, semillas: List[int] = [42, 43, 44], num_partidas: int = 10000):
    print("=" * 80)
    print("TAREA 3: EVALUACIÓN 10.000 PARTIDAS x 3 SEMILLAS (PI*, BFS CON GIRO, ALEATORIA)")
    print("=" * 80)
    
    # 1. Política pi*
    # 2. BFS con giro
    # 3. Aleatoria
    politica_bfs = PoliticaBFSConGiro(env)
    
    politicas = {
        "pi_optima": "pi* (Iteración de Valor)",
        "bfs_giro": "BFS Con Giro",
        "aleatoria": "Aleatoria",
    }
    
    resultados = {k: {} for k in politicas}
    
    for pol_key, pol_nombre in politicas.items():
        print(f"\nEvaluando {pol_nombre} en 3 semillas...")
        tasas_salida = []
        tasas_captura = []
        tasas_tiempo = []
        pasos_medios = []
        giros_medios = []
        retornos_medios_raw = []
        retornos_medios_desc = []
        gamma = float(env.config.hiperparametros.gamma)
        
        for sem in semillas:
            rng = np.random.default_rng(sem)
            conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
            pasos_ep = []
            giros_ep = []
            r_raw_ep = []
            r_desc_ep = []
            
            for _ in range(num_partidas):
                seed_partida = int(rng.integers(0, 100_000_000))
                obs, info = env.reset(seed=seed_partida)
                term = False
                trunc = False
                p = 0
                g_raw = 0.0
                g_desc = 0.0
                giros = 0
                
                while not (term or trunc):
                    s_idx = env.codificar_estado(obs)
                    if pol_key == "pi_optima":
                        a = int(pi_opt[s_idx])
                    elif pol_key == "bfs_giro":
                        a = politica_bfs.seleccionar_accion(obs)
                    else:  # aleatoria
                        val = env.acciones_validas(obs)
                        a = int(rng.choice(val))
                        
                    obs, r, term, trunc, info = env.step(a)
                    g_raw += r
                    g_desc += (gamma ** p) * r
                    p += 1
                    if info["giro_usado"]:
                        giros += 1
                        
                conteo[info["tipo_de_fin"]] += 1
                pasos_ep.append(p)
                giros_ep.append(giros)
                r_raw_ep.append(g_raw)
                r_desc_ep.append(g_desc)
                
            t_sal = (conteo["salida"] / num_partidas) * 100.0
            t_cap = (conteo["captura"] / num_partidas) * 100.0
            t_tie = (conteo["tiempo_agotado"] / num_partidas) * 100.0
            
            tasas_salida.append(t_sal)
            tasas_captura.append(t_cap)
            tasas_tiempo.append(t_tie)
            pasos_medios.append(np.mean(pasos_ep))
            giros_medios.append(np.mean(giros_ep))
            retornos_medios_raw.append(np.mean(r_raw_ep))
            retornos_medios_desc.append(np.mean(r_desc_ep))
            print(f"  Semilla {sem}: Salida={t_sal:.2f}%, Captura={t_cap:.2f}%, Tiempo={t_tie:.2f}%, Pasos={np.mean(pasos_ep):.1f}, R_raw={np.mean(r_raw_ep):.1f}, R_desc={np.mean(r_desc_ep):.2f}")
            
        # Calcular agregados
        m_sal = np.mean(tasas_salida)
        sem_sal = np.std(tasas_salida, ddof=1) / np.sqrt(len(semillas)) if len(semillas) > 1 else 0.0
        # Wilson / binomial general sobre 30.000 partidas
        total_salidas = int(round(m_sal * num_partidas * len(semillas) / 100.0))
        n_tot = num_partidas * len(semillas)
        p_hat = total_salidas / n_tot
        ic_bin_inf = max(0.0, (p_hat - 1.96 * np.sqrt(p_hat * (1 - p_hat) / n_tot)) * 100.0)
        ic_bin_sup = min(100.0, (p_hat + 1.96 * np.sqrt(p_hat * (1 - p_hat) / n_tot)) * 100.0)
        
        resultados[pol_key] = {
            "tasas_salida": tasas_salida,
            "tasas_captura": tasas_captura,
            "tasas_tiempo": tasas_tiempo,
            "media_salida": m_sal,
            "ic_salida": [ic_bin_inf, ic_bin_sup],
            "media_captura": np.mean(tasas_captura),
            "media_tiempo": np.mean(tasas_tiempo),
            "pasos_promedio": np.mean(pasos_medios),
            "giros_promedio": np.mean(giros_medios),
            "retorno_raw": np.mean(retornos_medios_raw),
            "retorno_desc": np.mean(retornos_medios_desc),
        }
        
    return resultados


def tarea_4_analisis_giros(env: CallesAvenidasEnv, pi_opt: np.ndarray, V_opt: np.ndarray):
    print("=" * 80)
    print("TAREA 4: ANÁLISIS DE EN QUÉ ESTADOS GIRA PI* Y EN CUÁLES NO (7X7)")
    print("=" * 80)
    
    N = env.tamano
    # Contar cuántas veces pi*(s) == 4 según mapa A/B y según cooldown
    conteo_giro = {
        ("A", "cd=0"): 0,
        ("A", "cd>0"): 0,
        ("B", "cd=0"): 0,
        ("B", "cd>0"): 0,
    }
    conteo_total = {
        ("A", "cd=0"): 0,
        ("A", "cd>0"): 0,
        ("B", "cd=0"): 0,
        ("B", "cd>0"): 0,
    }
    
    # También analizar para la posición fija del gato en inicio (1, 5)
    pos_gato_ini = env.inicio_gato
    giros_gato_fijo = {"A": [], "B": []}
    
    for s_idx in range(env.num_estados):
        st = env.decodificar_estado(s_idx)
        mapa_str = "A" if st.mapa == 0 else "B"
        cd_str = "cd=0" if st.cooldown_restante == 0 else "cd>0"
        
        conteo_total[(mapa_str, cd_str)] += 1
        if int(pi_opt[s_idx]) == 4:
            conteo_giro[(mapa_str, cd_str)] += 1
            if st.pos_gato == pos_gato_ini and st.cooldown_restante == 0:
                giros_gato_fijo[mapa_str].append(st.pos_raton)
                
    print("Conteo general de estados donde la acción óptima es GIRAR (4):")
    for k in [("A", "cd=0"), ("A", "cd>0"), ("B", "cd=0"), ("B", "cd>0")]:
        pct = (conteo_giro[k] / conteo_total[k]) * 100.0 if conteo_total[k] > 0 else 0.0
        print(f"  Mapa {k[0]}, {k[1]}: {conteo_giro[k]} / {conteo_total[k]} estados ({pct:.2f}%)")
        
    print("\nCon el gato en posición inicial (1, 5) y cooldown=0:")
    print(f"  Casillas del ratón donde pi* gira en Mapa A: {sorted(list(set(giros_gato_fijo['A'])))}")
    print(f"  Casillas del ratón donde pi* gira en Mapa B: {sorted(list(set(giros_gato_fijo['B'])))}")
    print()


if __name__ == "__main__":
    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    if ref is None:
        print("Calculando DP...")
        V_opt, Q_opt, pi_opt, deltas = iteracion_valor(env)
    else:
        V_opt = ref["V"]
        pi_opt = ref["politica"]
        
    t1 = tarea_1_v_estrella_vs_descontado(env, pi_opt, V_opt)
    t2 = tarea_2_desglose_partida(env, pi_opt)
    t4 = tarea_4_analisis_giros(env, pi_opt, V_opt)
    t3 = tarea_3_evaluacion_10k_semillas(env, pi_opt)

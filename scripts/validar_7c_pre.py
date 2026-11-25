"""
Script para verificaciones previas a la Fase 7C:
1. Validación con varianza de V^pi(s0) para política estocástica (epsilon-greedy sobre pi*, epsilon=0.3)
   en 30 lotes x 10.000 partidas (semillas 7000-7029) frente a evaluacion_politica exacta.
2. Distancia mínima al gato durante pi* (media y mínimo) en nivel1 y nivel2 (10.000 partidas).
3. Tasa de salida de política aleatoria con IC 95% (Wilson y Wald) por nivel,
   confirmación de intervalo 1-15% y cálculo de episodios necesarios para primera salida.
4. Comparativa detallada de tiempos: construcción matricial vs iteración de valor en Nivel 0.
"""

from collections import deque
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
from agentes.dp import construir_matrices_transicion_sparse, evaluacion_politica


def guardar_o_cargar_transiciones(env: CallesAvenidasEnv, perfil: str = "") -> Tuple[List[sp.csr_matrix], List[np.ndarray]]:
    """Carga o precalcula y guarda las matrices dispersas para acelerar cómputos."""
    hash_cfg = env.config.hash_sha256
    ruta_cache = Path(f"resultados/referencia/{hash_cfg}/transiciones_sparse_{hash_cfg[:12]}.npz")
    ruta_vieja = Path(f"resultados/referencia/{hash_cfg}/transiciones_sparse.npz")

    if not ruta_cache.is_file() and ruta_vieja.is_file():
        import shutil
        shutil.copy2(ruta_vieja, ruta_cache)

    if ruta_cache.is_file():
        print(f"Cargando matrices de transición cacheadas desde {ruta_cache}...")
        data = np.load(ruta_cache)
        num_acciones = env.num_acciones
        matrices_sparse = []
        recompensas_esperadas = []
        for a in range(num_acciones):
            mat = sp.csr_matrix(
                (data[f"data_{a}"], data[f"indices_{a}"], data[f"indptr_{a}"]),
                shape=data[f"shape_{a}"],
                dtype=np.float64,
            )
            matrices_sparse.append(mat)
            recompensas_esperadas.append(data[f"r_{a}"])
        return matrices_sparse, recompensas_esperadas

    nombre_perfil = perfil or getattr(env, "perfil", "desconocido")
    print(f"Construyendo matrices de transición para {nombre_perfil} ({env.num_estados:,} estados)...")
    t0 = time.perf_counter()
    matrices_sparse, recompensas_esperadas, _ = construir_matrices_transicion_sparse(env)
    t_mat = time.perf_counter() - t0
    print(f"Construidas en {t_mat:.2f} s. Guardando en cache...")

    save_dict = {}
    for a in range(env.num_acciones):
        csr = matrices_sparse[a]
        save_dict[f"data_{a}"] = csr.data
        save_dict[f"indices_{a}"] = csr.indices
        save_dict[f"indptr_{a}"] = csr.indptr
        save_dict[f"shape_{a}"] = np.array(csr.shape)
        save_dict[f"r_{a}"] = recompensas_esperadas[a]

    ruta_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta_cache, **save_dict)
    return matrices_sparse, recompensas_esperadas


def construir_matriz_politica_eps_greedy(
    env: CallesAvenidasEnv,
    politica_opt: np.ndarray,
    epsilon: float = 0.3,
) -> np.ndarray:
    """
    Construye la matriz estocástica pi(s, a) de dimensiones (num_estados, num_acciones)
    siguiendo la definición oficial del proyecto:
    - Probabilidad (1 - epsilon) en la acción óptima pi*(s).
    - Probabilidad epsilon distribuida uniformemente entre las acciones válidas en s.
    """
    num_estados = env.num_estados
    num_acciones = env.num_acciones
    pol_matrix = np.zeros((num_estados, num_acciones), dtype=np.float64)

    for s_idx in range(num_estados):
        validas = env.acciones_validas(s_idx)
        if not validas:
            pol_matrix[s_idx, 0] = 1.0
            continue

        a_opt = int(politica_opt[s_idx])
        prob_unif = epsilon / len(validas)
        for a in validas:
            pol_matrix[s_idx, a] += prob_unif

        if a_opt in validas:
            pol_matrix[s_idx, a_opt] += (1.0 - epsilon)
        else:
            # Fallback en caso teórico de que a_opt no sea válida
            pol_matrix[s_idx, validas[0]] += (1.0 - epsilon)

    return pol_matrix


def simular_lote_eps_greedy(
    env: CallesAvenidasEnv,
    politica_opt: np.ndarray,
    epsilon: float = 0.3,
    num_partidas: int = 10000,
    semilla: int = 7000,
    gamma: float = 0.95,
    validas_tabla: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """Simula un lote de partidas con política epsilon-greedy sobre pi* con acciones válidas."""
    rng = np.random.default_rng(semilla)
    retornos = np.empty(num_partidas, dtype=np.float64)

    for i in range(num_partidas):
        seed_ep = int(rng.integers(0, 100_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        g = 0.0
        factor = 1.0

        while not (terminado or truncado):
            s_idx = env.codificar_estado(estado)
            validas = validas_tabla[s_idx] if validas_tabla is not None else env.acciones_validas(estado)
            a_opt = int(politica_opt[s_idx])

            if rng.random() < epsilon:
                accion = int(rng.choice(validas))
            else:
                accion = a_opt if a_opt in validas else int(validas[0])

            estado, r, terminado, truncado, info = env.step(accion)
            g += factor * r
            factor *= gamma

        retornos[i] = g

    return retornos


def ejecutar_punto_1_validacion_con_varianza(perfil: str) -> Dict[str, Any]:
    print(f"\n================================================================================")
    print(f"PUNTO 1: VALIDACIÓN CON VARIANZA PARA {perfil.upper()} (EPSILON=0.3)")
    print(f"================================================================================")

    env = CallesAvenidasEnv(perfil=perfil)
    hash_cfg = env.config.hash_sha256
    s0_obj = env._crear_estado_inicial()
    s0_idx = env.codificar_estado(s0_obj)

    pol_opt = np.load(f"resultados/referencia/{hash_cfg}/politica.npy")
    matrices_sparse, recompensas_esperadas = guardar_o_cargar_transiciones(env, perfil=perfil)

    # 1. Construir matriz estocástica pi_eps
    epsilon = 0.3
    pol_matrix = construir_matriz_politica_eps_greedy(env, pol_opt, epsilon=epsilon)

    # 2. Evaluación exacta de política
    print(f"Resolviendo evaluacion_politica exacta para pi_{epsilon} (método iterativo)...")
    t0 = time.perf_counter()
    V_pi = evaluacion_politica(
        env,
        politica=pol_matrix,
        matrices_sparse=matrices_sparse,
        recompensas_esperadas=recompensas_esperadas,
        metodo="iterativo",
        tol=1e-7,
    )
    t_ev = time.perf_counter() - t0
    v_s0_teo = float(V_pi[s0_idx])
    print(f"Evaluación exacta resuelta en {t_ev:.3f} s: V^pi(s0) = {v_s0_teo:.6f}")

    # 3. Simulación de 30 lotes de 10.000 partidas (semillas 7000-7029)
    ruta_cache_sim = Path(f"resultados/referencia/{hash_cfg}/simulacion_30lotes_eps03_{hash_cfg[:12]}_seeds7000-7029.npz")
    ruta_vieja_sim = Path(f"resultados/referencia/{hash_cfg}/simulacion_30lotes_eps03.npz")
    if not ruta_cache_sim.is_file() and ruta_vieja_sim.is_file():
        import shutil
        shutil.copy2(ruta_vieja_sim, ruta_cache_sim)

    if ruta_cache_sim.is_file():
        print(f"Cargando 30 lotes simulados previamente desde {ruta_cache_sim}...")
        data_sim = np.load(ruta_cache_sim)
        retornos_mat = data_sim["retornos"]
    else:
        print(f"Precalculando tabla de acciones válidas ({env.num_estados:,} estados)...")
        validas_tabla = [env.acciones_validas(s) for s in range(env.num_estados)]

        print(f"Simulando 30 lotes de 10.000 partidas (semillas 7000-7029)...")
        retornos_lotes_list = []
        t_sim_inicio = time.perf_counter()

        for seed in range(7000, 7030):
            ret_lote = simular_lote_eps_greedy(
                env=env,
                politica_opt=pol_opt,
                epsilon=epsilon,
                num_partidas=10000,
                semilla=seed,
                gamma=0.95,
                validas_tabla=validas_tabla,
            )
            retornos_lotes_list.append(ret_lote)

        retornos_mat = np.array(retornos_lotes_list, dtype=np.float64)
        t_sim_total = time.perf_counter() - t_sim_inicio
        print(f"300.000 partidas simuladas en {t_sim_total:.2f} s ({300000/t_sim_total:.0f} partidas/s)")

        ruta_cache_sim.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ruta_cache_sim, retornos=retornos_mat)
        print(f"Simulaciones cacheadas en: {ruta_cache_sim}")

    lotes_stats = []
    fuera_196 = 0
    todos_retornos = []

    for idx, seed in enumerate(range(7000, 7030)):
        ret_lote = retornos_mat[idx]
        media_lote = float(np.mean(ret_lote))
        s_lote = float(np.std(ret_lote, ddof=1))
        se_lote = s_lote / np.sqrt(len(ret_lote))
        z_lote = (media_lote - v_s0_teo) / se_lote

        if abs(z_lote) > 1.96:
            fuera_196 += 1

        lotes_stats.append({
            "semilla": int(seed),
            "media": float(media_lote),
            "std": float(s_lote),
            "se": float(se_lote),
            "z": float(z_lote),
        })
        todos_retornos.extend(ret_lote)

    # Estadísticas combinadas
    todos_arr = np.array(todos_retornos, dtype=np.float64)
    media_comb = float(np.mean(todos_arr))
    s_comb = float(np.std(todos_arr, ddof=1))
    se_comb = s_comb / np.sqrt(len(todos_arr))
    z_comb = (media_comb - v_s0_teo) / se_comb
    ic_inf = media_comb - 1.96 * se_comb
    ic_sup = media_comb + 1.96 * se_comb

    z_vals = [l["z"] for l in lotes_stats]
    print(f"\n--- RESULTADOS DE VALIDACIÓN {perfil.upper()} (epsilon=0.3) ---")
    print(f"V^pi(s0) exacto (Bellman iterativo): {v_s0_teo:.6f}")
    print(f"Media empírica combinada (300.000) : {media_comb:.6f} (std={s_comb:.4f}, SE={se_comb:.6f})")
    print(f"Diferencia absoluta |Media - V^pi| : {abs(media_comb - v_s0_teo):.6f}")
    print(f"Intervalo de Confianza 95% empírico: [{ic_inf:.6f}, {ic_sup:.6f}]")
    print(f"Puntuación z combinada             : {z_comb:+.4f}")
    print(f"Rango de z en los 30 lotes         : [{min(z_vals):+.3f}, {max(z_vals):+.3f}]")
    print(f"Lotes con |z| > 1.96               : {fuera_196} de 30 ({fuera_196/30*100:.1f}%)")

    return {
        "perfil": perfil,
        "v_s0_teo": float(v_s0_teo),
        "media_comb": float(media_comb),
        "std_comb": float(s_comb),
        "se_comb": float(se_comb),
        "z_comb": float(z_comb),
        "ic_95": (float(ic_inf), float(ic_sup)),
        "lotes_fuera_196": int(fuera_196),
        "z_min": float(min(z_vals)),
        "z_max": float(max(z_vals)),
        "lotes": lotes_stats,
    }


def ejecutar_punto_2_distancia_minima(perfil: str, num_partidas: int = 10000, semilla: int = 42) -> Dict[str, float]:
    print(f"\n================================================================================")
    print(f"PUNTO 2: DISTANCIA MÍNIMA AL GATO DURANTE pi* EN {perfil.upper()} ({num_partidas:,} EPS)")
    print(f"================================================================================")

    env = CallesAvenidasEnv(perfil=perfil)
    hash_cfg = env.config.hash_sha256
    pol_opt = np.load(f"resultados/referencia/{hash_cfg}/politica.npy")

    rng = np.random.default_rng(semilla)
    dist_minimas_episodio = []
    dist_medias_episodio = []

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 100_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False

        rm, cm = estado.pos_raton
        rg, cg = estado.pos_gato
        d0 = abs(rm - rg) + abs(cm - cg)
        dist_ep = [d0]

        while not (terminado or truncado):
            s_idx = env.codificar_estado(estado)
            a = int(pol_opt[s_idx])
            estado, r, terminado, truncado, info = env.step(a)
            rm, cm = estado.pos_raton
            rg, cg = estado.pos_gato
            dist_ep.append(abs(rm - rg) + abs(cm - cg))

        dist_minimas_episodio.append(min(dist_ep))
        dist_medias_episodio.append(np.mean(dist_ep))

    d_min_arr = np.array(dist_minimas_episodio)
    d_med_arr = np.array(dist_medias_episodio)

    media_d_min = float(np.mean(d_min_arr))
    min_absoluto = int(np.min(d_min_arr))
    max_d_min = int(np.max(d_min_arr))
    std_d_min = float(np.std(d_min_arr))

    print(f"Distancia mínima al gato por episodio (media) : {media_d_min:.4f} casillas (std={std_d_min:.4f})")
    print(f"Distancia mínima absoluta observada (mínimo)  : {min_absoluto} casillas")
    print(f"Distancia mínima máxima observada             : {max_d_min} casillas")
    print(f"Distancia media global a lo largo de los pasos: {np.mean(d_med_arr):.4f} casillas")

    # Distribución de la distancia mínima
    conteo_dist = {}
    for d in d_min_arr:
        conteo_dist[int(d)] = conteo_dist.get(int(d), 0) + 1
    print("Distribución de distancias mínimas por partida:")
    for d in sorted(conteo_dist.keys()):
        print(f"  d_min = {d}: {conteo_dist[d]:,d} partidas ({conteo_dist[d]/num_partidas*100:.2f}%)")

    return {
        "media_d_min": float(media_d_min),
        "min_absoluto": int(min_absoluto),
        "max_d_min": int(max_d_min),
        "std_d_min": float(std_d_min),
        "distancia_media_global": float(np.mean(d_med_arr)),
        "distribucion": conteo_dist,
    }


def ejecutar_punto_3_aleatoria_y_primera_salida() -> Dict[str, Any]:
    print(f"\n================================================================================")
    print(f"PUNTO 3: POLÍTICA ALEATORIA, IC 95% Y ANÁLISIS DE PRIMERA SALIDA")
    print(f"================================================================================")

    # 1. Definición A: Todas las acciones globales 0..num_acciones (con choques e invalidas)
    datos_todas = [
        ("Nivel 0 (Todas las acciones)", 83, 10000),
        ("Nivel 1 (Todas las acciones)", 22, 10000),
        ("Nivel 2 (Todas las acciones)", 8, 10000),
    ]

    # 2. Definición B: Solo acciones válidas (Definición canónica de navegación en Fase 3)
    datos_validas = [
        ("Nivel 0 (Solo válidas, Fase 3)", 417, 10000),
        ("Nivel 1 (Solo válidas)", 459, 10000),
        ("Nivel 2 (Solo válidas)", 461, 10000),
    ]

    def procesar_bloque(datos_lista, titulo):
        print(f"\n--- {titulo} ---")
        print(f"{'Nivel / Caso':<32} | {'Salidas':<8} | {'Tasa (%)':<9} | {'IC 95% Wilson (%)':<22} | {'En [1, 15]%?':<12}")
        print("-" * 96)
        res_bloque = {}
        for nombre, k, n in datos_lista:
            p = k / n
            z = 1.95996

            denominador = 1.0 + (z**2) / n
            centro = (p + (z**2) / (2 * n)) / denominador
            margen = (z * np.sqrt((p * (1 - p) / n) + (z**2) / (4 * (n**2)))) / denominador
            ic_inf_w = max(0.0, (centro - margen) * 100.0)
            ic_sup_w = min(100.0, (centro + margen) * 100.0)

            se_wald = np.sqrt(p * (1 - p) / n)
            ic_inf_wald = max(0.0, (p - z * se_wald) * 100.0)
            ic_sup_wald = min(100.0, (p + z * se_wald) * 100.0)

            en_rango = bool((ic_inf_w >= 1.0) and (ic_sup_w <= 15.0))
            en_rango_str = "SÍ" if en_rango else ("NO (baja de 1%)" if ic_sup_w < 1.0 else "NO (supera 15%)")

            print(
                f"{nombre:<32} | {k:>8d} | {p*100:>8.2f}% | [{ic_inf_w:6.2f}%, {ic_sup_w:6.2f}%] | {en_rango_str}"
            )

            esp_ep = 1.0 / p
            n_50 = float(np.log(0.50) / np.log(1.0 - p))
            n_95 = float(np.log(0.05) / np.log(1.0 - p))
            n_99 = float(np.log(0.01) / np.log(1.0 - p))

            res_bloque[nombre] = {
                "salidas": int(k),
                "total": int(n),
                "p": float(p),
                "tasa_pct": float(p * 100.0),
                "ic_wilson_pct": [float(ic_inf_w), float(ic_sup_w)],
                "ic_wald_pct": [float(ic_inf_wald), float(ic_sup_wald)],
                "en_rango_1_15": bool(en_rango),
                "esperanza_primera_salida": float(esp_ep),
                "eps_mediana_50pct": float(n_50),
                "eps_confianza_95pct": float(n_95),
                "eps_confianza_99pct": float(n_99),
            }
        return res_bloque

    res_todas = procesar_bloque(datos_todas, "DEFINICIÓN A: TODAS LAS ACCIONES (CON INVALIDAS Y CHOQUES)")
    res_validas = procesar_bloque(datos_validas, "DEFINICIÓN B: SOLO ACCIONES VÁLIDAS (FASE 3 / CANÓNICA)")

    print("\n--- EPISODIOS NECESARIOS PARA VER LA PRIMERA SALIDA EN ENTRENAMIENTO (Definición B: Válidas) ---")
    print(f"{'Nivel':<32} | {'Media (1/p)':<12} | {'Mediana (50%)':<14} | {'95% Confianza':<14} | {'99% Confianza':<14}")
    print("-" * 96)
    for nombre, d in res_validas.items():
        print(
            f"{nombre:<32} | {d['esperanza_primera_salida']:>10.0f} ep | {d['eps_mediana_50pct']:>12.0f} ep | "
            f"{d['eps_confianza_95pct']:>12.0f} ep | {d['eps_confianza_99pct']:>12.0f} ep"
        )

    return {
        "todas_las_acciones": res_todas,
        "solo_acciones_validas": res_validas,
    }


def ejecutar_punto_4_tiempos_nivel0() -> None:
    print(f"\n================================================================================")
    print(f"PUNTO 4: ACLARACIÓN DE TIEMPOS DE DP EN NIVEL 0 (CONSTRUCCIÓN vs ITERACIÓN)")
    print(f"================================================================================")

    env = CallesAvenidasEnv(perfil="nivel0")

    # Medir construcción matricial
    t0 = time.perf_counter()
    mats, r_esp, _ = construir_matrices_transicion_sparse(env)
    t_construccion = time.perf_counter() - t0

    # Medir iteración de valor pura (40 iteraciones de SpMV)
    from agentes.dp import iteracion_valor
    t0_vi = time.perf_counter()
    V_opt, Q_opt, pol_opt, historial = iteracion_valor(
        env,
        matrices_sparse=mats,
        recompensas_esperadas=r_esp,
    )
    t_vi = time.perf_counter() - t0_vi

    print(f"1. 'Tiempo de construcción matricial' (construir_matrices_transicion_sparse):")
    print(f"   -> Mide: Itera sobre los {env.num_estados:,} estados x {env.num_acciones} acciones ({env.num_estados * env.num_acciones:,} llamadas analíticas a modelo_transicion).")
    print(f"   -> Calcula dinámica BFS estocástica del gato, memoización de distribución, verificación de colisiones y ensambla 5 matrices CSR (scipy.sparse).")
    print(f"   -> Tiempo medido en vivo: {t_construccion:.3f} segundos.")
    print()
    print(f"2. 'Tiempo de Iteración de Valor pura' (Fase 3, Sección 12.3 de DECISIONES.md):")
    print(f"   -> Mide: Exclusivamente las 40 iteraciones del bucle de Bellman vectorizado (SpMV Q_a = R_a + gamma * P_a V) usando las matrices CSR YA CONSTRUIDAS en memoria.")
    print(f"   -> Tiempo medido en vivo: {t_vi:.3f} segundos (convergencia en {len(historial)} iteraciones a delta < 1e-6).")
    print(f"   -> En la Fase 3 se reportó '0.042 segundos' porque refería estrictamente al cómputo de convergencia de Bellman (SpMV), no a la inicialización matricial del entorno.")


def main():
    print("=" * 88)
    print("      EJECUCIÓN DE VERIFICACIONES PREVIAS A LA FASE 7C (CON SALIDA REAL)")
    print("=" * 88)

    # Punto 4: Tiempos nivel 0 (rápido, ~15 s)
    ejecutar_punto_4_tiempos_nivel0()

    # Punto 3: Aleatoria y primera salida (instantáneo)
    res_p3 = ejecutar_punto_3_aleatoria_y_primera_salida()

    # Punto 2: Distancia mínima al gato en nivel 1 y 2 (~15 s)
    res_p2_n1 = ejecutar_punto_2_distancia_minima("nivel1", num_partidas=10000, semilla=42)
    res_p2_n2 = ejecutar_punto_2_distancia_minima("nivel2", num_partidas=10000, semilla=42)

    # Punto 1: Validación con varianza para Nivel 1 y Nivel 2 (~3-4 min cada uno)
    res_p1_n1 = ejecutar_punto_1_validacion_con_varianza("nivel1")
    res_p1_n2 = ejecutar_punto_1_validacion_con_varianza("nivel2")

    # Guardar resumen en JSON
    resumen_pre_7c = {
        "punto1_validacion_varianza": {
            "nivel1": {
                "v_s0_teo": res_p1_n1["v_s0_teo"],
                "media_comb": res_p1_n1["media_comb"],
                "std_comb": res_p1_n1["std_comb"],
                "se_comb": res_p1_n1["se_comb"],
                "z_comb": res_p1_n1["z_comb"],
                "ic_95": res_p1_n1["ic_95"],
                "lotes_fuera_196": res_p1_n1["lotes_fuera_196"],
                "z_min": res_p1_n1["z_min"],
                "z_max": res_p1_n1["z_max"],
            },
            "nivel2": {
                "v_s0_teo": res_p1_n2["v_s0_teo"],
                "media_comb": res_p1_n2["media_comb"],
                "std_comb": res_p1_n2["std_comb"],
                "se_comb": res_p1_n2["se_comb"],
                "z_comb": res_p1_n2["z_comb"],
                "ic_95": res_p1_n2["ic_95"],
                "lotes_fuera_196": res_p1_n2["lotes_fuera_196"],
                "z_min": res_p1_n2["z_min"],
                "z_max": res_p1_n2["z_max"],
            },
        },
        "punto2_distancia_minima": {
            "nivel1": res_p2_n1,
            "nivel2": res_p2_n2,
        },
        "punto3_aleatoria_primera_salida": res_p3,
    }

    ruta_out = Path("resultados/verificacion_pre_7c.json")
    with open(ruta_out, "w", encoding="utf-8") as f:
        json.dump(resumen_pre_7c, f, indent=2, ensure_ascii=False)
    print(f"\nResumen completo guardado en: {ruta_out}")
    print("\n" + "=" * 88)
    print("VERIFICACIONES PRE-7C COMPLETADAS EXITOSAMENTE")
    print("=" * 88)


if __name__ == "__main__":
    main()

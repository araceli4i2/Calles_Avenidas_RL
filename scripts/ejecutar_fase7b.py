"""
Módulo ejecutor y generador de resultados para la Fase 7B:
Programación Dinámica en Nivel 1 y Nivel 2.

Ejecuta y reporta:
1. V*(s0), iteraciones, tiempo y memoria de DP para nivel1 y nivel2.
   Persistencia en resultados/referencia/<hash>/.
2. Simulación de pi* (10.000 partidas): salida, capturas, pasos, giros,
   usos de túnel y sprint por partida (media y fracción de partidas).
3. Valor de cada habilidad: V*(nivel1) - V*(nivel0) y V*(nivel2) - V*(nivel1) en s0.
4. Validación V*(s0) vs simulación en 30 lotes de 10.000 partidas (semillas 7000-7029).
5. Calibración: política aleatoria, BFS con giro y BFS con habilidades (10.000 partidas).
6. Confirmación de hashes independientes para nivel0, nivel1 y nivel2.
"""

from collections import deque
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
from agentes.dp import (
    construir_matrices_transicion_sparse,
    iteracion_valor,
    guardar_referencia_dp,
)


class PoliticaBFSConHabilidades:
    """
    Política heurística: BFS extendida con habilidades especiales.
    - Evalúa sprint si está activo y reduce la distancia a la salida en 2.
    - Evalúa túnel si está activo y reduce la distancia a través de una pared.
    - Evalúa giro si cooldown == 0 y reduce la distancia en el mapa opuesto.
    - En caso contrario, avanza por el paso BFS estándar hacia la salida.
    """

    def __init__(self, env: CallesAvenidasEnv):
        self.env = env
        self.salida = env.salida
        self._tablas_distancia: Dict[int, Dict[Tuple[int, int], int]] = self._precalcular_distancias()

    def _precalcular_distancias(self) -> Dict[int, Dict[Tuple[int, int], int]]:
        tablas = {}
        for mapa_idx in [0, 1]:
            dist: Dict[Tuple[int, int], int] = {self.salida: 0}
            cola = deque([(self.salida, 0)])
            while cola:
                act, d = cola.popleft()
                for v in self.env.obtener_vecinos_legales(act, mapa_idx):
                    if v not in dist:
                        dist[v] = d + 1
                        cola.append((v, d + 1))
            tablas[mapa_idx] = dist
        return tablas

    def seleccionar_accion(self, estado: Estado) -> int:
        mapa_actual = estado.mapa
        mapa_opuesto = 1 - estado.mapa
        rm, cm = estado.pos_raton
        dist_actual = self._tablas_distancia[mapa_actual].get((rm, cm), float("inf"))

        accs_validas = set(self.env.acciones_validas(estado))

        # 1. Evaluar Sprint si está disponible y acorta el camino en 2
        if self.env.sprint_activo and estado.cargas_sprint > 0:
            mejor_sprint = None
            mejor_d_spr = dist_actual
            for a, (dr, dc) in self.env.deltas_sprint.items():
                if a in accs_validas:
                    dest = (rm + 2 * dr, cm + 2 * dc)
                    d = self._tablas_distancia[mapa_actual].get(dest, float("inf"))
                    if d < mejor_d_spr:
                        mejor_d_spr = d
                        mejor_sprint = a
            if mejor_sprint is not None and mejor_d_spr <= dist_actual - 2:
                return mejor_sprint

        # 2. Evaluar Túnel si está disponible y reduce la distancia
        if self.env.tunel_activo and estado.cargas_tunel > 0:
            mejor_tunel = None
            mejor_d_tun = dist_actual
            for a, (dr, dc) in self.env.deltas_tunel.items():
                if a in accs_validas:
                    dest = (rm + dr, cm + dc)
                    d = self._tablas_distancia[mapa_actual].get(dest, float("inf"))
                    if d < mejor_d_tun:
                        mejor_d_tun = d
                        mejor_tunel = a
            if mejor_tunel is not None and mejor_d_tun < dist_actual:
                return mejor_tunel

        # 3. Evaluar Giro si está disponible
        if self.env.ACCION_GIRAR in accs_validas and estado.cooldown_restante == 0:
            dist_opuesto = self._tablas_distancia[mapa_opuesto].get((rm, cm), float("inf"))
            if dist_opuesto < dist_actual:
                return self.env.ACCION_GIRAR

        # 4. Movimiento ordinario por BFS
        mejor_mov = None
        mejor_d_mov = float("inf")
        for a, (dr, dc) in self.env.deltas_accion.items():
            if a in accs_validas:
                dest = (rm + dr, cm + dc)
                d = self._tablas_distancia[mapa_actual].get(dest, float("inf"))
                if d < mejor_d_mov:
                    mejor_d_mov = d
                    mejor_mov = a

        if mejor_mov is not None:
            return mejor_mov

        # Fallback a cualquier acción válida
        return list(accs_validas)[0] if accs_validas else self.env.ACCION_ARRIBA


def simular_pi_habilidades(
    env: CallesAvenidasEnv,
    politica: np.ndarray,
    num_partidas: int = 10000,
    semilla: int = 42,
) -> Dict[str, Any]:
    """
    Simula pi* registrando métricas de salida, captura, pasos, giros,
    y conteo detallado de usos de túnel y sprint.
    """
    rng = np.random.default_rng(semilla)
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_lista = []
    giros_lista = []
    tunel_lista = []
    sprint_lista = []
    recompensas_lista = []

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 100_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        r_acum = 0.0
        giros_ep = 0
        tunel_ep = 0
        sprint_ep = 0

        while not (terminado or truncado):
            s_idx = env.codificar_estado(estado)
            accion = int(politica[s_idx])
            estado, r, terminado, truncado, info = env.step(accion)
            r_acum += r

            hab = info.get("habilidad_usada")
            if hab == "tunel":
                tunel_ep += 1
            elif hab == "sprint":
                sprint_ep += 1

            if info.get("giro_usado", False):
                giros_ep += 1

        conteo[info["tipo_de_fin"]] += 1
        pasos_lista.append(info["pasos"])
        giros_lista.append(giros_ep)
        tunel_lista.append(tunel_ep)
        sprint_lista.append(sprint_ep)
        recompensas_lista.append(r_acum)

    n = float(num_partidas)
    return {
        "num_partidas": num_partidas,
        "semilla": semilla,
        "tasa_salida_pct": (conteo["salida"] / n) * 100.0,
        "tasa_captura_pct": (conteo["captura"] / n) * 100.0,
        "tasa_tiempo_agotado_pct": (conteo["tiempo_agotado"] / n) * 100.0,
        "pasos_promedio": float(np.mean(pasos_lista)),
        "giros_promedio": float(np.mean(giros_lista)),
        "recompensa_promedio": float(np.mean(recompensas_lista)),
        "tunel_usos_media": float(np.mean(tunel_lista)),
        "tunel_fraccion_partidas_pct": float(np.mean([t > 0 for t in tunel_lista])) * 100.0,
        "sprint_usos_media": float(np.mean(sprint_lista)),
        "sprint_fraccion_partidas_pct": float(np.mean([s > 0 for s in sprint_lista])) * 100.0,
    }


def ejecutar_dp_completo(perfil: str) -> Dict[str, Any]:
    """
    Ejecuta DP (construcción de matrices + iteración de valor) midiendo tiempo y memoria.
    Guarda la referencia oficial en resultados/referencia/<hash>/.
    """
    print(f"\n==================== EJECUTANDO DP PARA {perfil.upper()} ====================")
    env = CallesAvenidasEnv(perfil=perfil)
    hash_cfg = env.config.hash_sha256
    print(f"Perfil: {perfil} | Hash: {hash_cfg}")
    print(f"Dimensiones: {env.tamano}x{env.tamano} | Estados: {env.num_estados:,} | Acciones: {env.num_acciones}")

    tracemalloc.start()
    t_inicio = time.perf_counter()

    matrices_sparse, recompensas_esperadas, _ = construir_matrices_transicion_sparse(env)
    t_matrices = time.perf_counter() - t_inicio
    print(f"Matrices de transición construidas en {t_matrices:.3f} s")

    t_vi_inicio = time.perf_counter()
    V_opt, Q_opt, politica_opt, historial_deltas = iteracion_valor(
        env,
        matrices_sparse=matrices_sparse,
        recompensas_esperadas=recompensas_esperadas,
    )
    t_vi = time.perf_counter() - t_vi_inicio
    t_total = time.perf_counter() - t_inicio

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_mb = peak_mem / (1024 * 1024)

    # Identificar s0
    s0_obj = env._crear_estado_inicial()
    s0_idx = env.codificar_estado(s0_obj)
    v_s0 = float(V_opt[s0_idx])

    print(f"Iteraciones de convergencia: {len(historial_deltas)} (delta final = {historial_deltas[-1]:.2e})")
    print(f"Tiempo total: {t_total:.3f} s (Matrices: {t_matrices:.3f} s, VI: {t_vi:.3f} s)")
    print(f"Memoria pico: {mem_mb:.2f} MB")
    print(f"V*(s0) = {v_s0:.6f} en s0={s0_obj.como_tupla()} (índice {s0_idx})")

    # Simulación de pi* (10.000 partidas)
    print("\nSimulando pi* en 10.000 partidas...")
    metricas_sim = simular_pi_habilidades(env, politica_opt, num_partidas=10000, semilla=42)
    print(f"  - Tasa de salida        : {metricas_sim['tasa_salida_pct']:.2f}%")
    print(f"  - Tasa de captura       : {metricas_sim['tasa_captura_pct']:.2f}%")
    print(f"  - Pasos promedio        : {metricas_sim['pasos_promedio']:.2f}")
    print(f"  - Giros promedio        : {metricas_sim['giros_promedio']:.2f}")
    print(f"  - Túnel usos (media)    : {metricas_sim['tunel_usos_media']:.4f}")
    print(f"  - Túnel partidas con uso: {metricas_sim['tunel_fraccion_partidas_pct']:.2f}%")
    print(f"  - Sprint usos (media)   : {metricas_sim['sprint_usos_media']:.4f}")
    print(f"  - Sprint partidas con uso: {metricas_sim['sprint_fraccion_partidas_pct']:.2f}%")
    print(f"  - Recompensa promedio   : {metricas_sim['recompensa_promedio']:.2f}")

    # Guardar referencia
    carpeta_ref = guardar_referencia_dp(
        env=env,
        V_opt=V_opt,
        Q_opt=Q_opt,
        politica_opt=politica_opt,
        historial_deltas=historial_deltas,
        tiempo_segundos=t_total,
        metricas_sim=metricas_sim,
    )
    print(f"Referencia guardada en: {carpeta_ref}")

    return {
        "perfil": perfil,
        "env": env,
        "hash": hash_cfg,
        "num_estados": env.num_estados,
        "num_acciones": env.num_acciones,
        "v_s0": v_s0,
        "s0_idx": s0_idx,
        "iteraciones": len(historial_deltas),
        "tiempo_total_s": t_total,
        "tiempo_matrices_s": t_matrices,
        "tiempo_vi_s": t_vi,
        "memoria_mb": mem_mb,
        "V_opt": V_opt,
        "Q_opt": Q_opt,
        "politica_opt": politica_opt,
        "metricas_sim": metricas_sim,
    }


def validar_lotes_simulacion(
    env: CallesAvenidasEnv,
    V_opt: np.ndarray,
    politica: np.ndarray,
    s0_idx: int,
    semillas_rango: range = range(7000, 7030),
    partidas_por_lote: int = 10000,
) -> Dict[str, Any]:
    """
    Valida V*(s0) vs 30 lotes independientes de 10.000 partidas descontadas (gamma=0.95).
    Calcula z por lote, cuenta lotes fuera de [-1.96, +1.96], y calcula z combinado.
    """
    v_s0_teo = float(V_opt[s0_idx])
    gamma = 0.95
    lotes_stats = []
    todos_retornos_descontados = []
    fuera_196 = 0

    print(f"\n--- Validación de V*(s0)={v_s0_teo:.6f} en {len(semillas_rango)} lotes de {partidas_por_lote:,} partidas ---")

    for seed in semillas_rango:
        rng = np.random.default_rng(seed)
        retornos_lote = []

        for _ in range(partidas_por_lote):
            seed_ep = int(rng.integers(0, 100_000_000))
            estado, info = env.reset(seed=seed_ep)
            terminado = False
            truncado = False
            g_descontado = 0.0
            factor_gamma = 1.0

            while not (terminado or truncado):
                s_idx = env.codificar_estado(estado)
                accion = int(politica[s_idx])
                estado, r, terminado, truncado, info = env.step(accion)
                g_descontado += factor_gamma * r
                factor_gamma *= gamma

            retornos_lote.append(g_descontado)

        retornos_lote = np.array(retornos_lote, dtype=np.float64)
        media_lote = float(np.mean(retornos_lote))
        s_lote = float(np.std(retornos_lote, ddof=1))
        se_lote = s_lote / np.sqrt(partidas_por_lote)
        z_lote = (media_lote - v_s0_teo) / se_lote

        if abs(z_lote) > 1.96:
            fuera_196 += 1

        lotes_stats.append({
            "semilla": seed,
            "media": media_lote,
            "std": s_lote,
            "se": se_lote,
            "z": z_lote,
        })
        todos_retornos_descontados.extend(retornos_lote)

    # Estadísticas combinadas sobre las 300.000 partidas
    todos_arr = np.array(todos_retornos_descontados, dtype=np.float64)
    media_comb = float(np.mean(todos_arr))
    s_comb = float(np.std(todos_arr, ddof=1))
    se_comb = s_comb / np.sqrt(len(todos_arr))
    z_comb = (media_comb - v_s0_teo) / se_comb

    ic_inf = media_comb - 1.96 * se_comb
    ic_sup = media_comb + 1.96 * se_comb

    z_valores = [l["z"] for l in lotes_stats]
    print(f"Total lotes evaluados               : {len(semillas_rango)} (300.000 partidas)")
    print(f"Media combinada de retorno          : {media_comb:.6f} (SE = {se_comb:.6f})")
    print(f"Intervalo de Confianza 95% empírico : [{ic_inf:.6f}, {ic_sup:.6f}]")
    print(f"V*(s0) teórico de Bellman           : {v_s0_teo:.6f}")
    print(f"Puntuación z combinada              : {z_comb:+.4f}")
    print(f"Rango de z en los 30 lotes          : [{min(z_valores):+.3f}, {max(z_valores):+.3f}]")
    print(f"Lotes con |z| > 1.96 (fuera IC 95%) : {fuera_196} de {len(semillas_rango)} ({fuera_196/len(semillas_rango)*100:.1f}%)")

    return {
        "v_s0_teo": v_s0_teo,
        "media_combinada": media_comb,
        "se_combinado": se_comb,
        "z_combinado": z_comb,
        "ic_95": (ic_inf, ic_sup),
        "lotes_fuera_196": fuera_196,
        "total_lotes": len(semillas_rango),
        "lotes": lotes_stats,
    }


def calibrar_politicas_por_nivel(perfil: str, num_partidas: int = 10000, semilla: int = 42) -> Dict[str, Dict[str, float]]:
    """
    Calibra el entorno en el nivel indicado con políticas de referencia:
    1. Política Aleatoria
    2. Política BFS Con Giro
    3. Política BFS Con Habilidades
    """
    print(f"\n--- CALIBRACIÓN DE POLÍTICAS EN {perfil.upper()} ({num_partidas:,} PARTIDAS) ---")
    env = CallesAvenidasEnv(perfil=perfil)

    from agentes.politicas_referencia import PoliticaBFSConGiro

    pol_con_giro = PoliticaBFSConGiro(env)
    pol_con_hab = PoliticaBFSConHabilidades(env)

    politicas = [
        ("Aleatoria", None),
        ("BFS Con Giro", pol_con_giro),
        ("BFS Con Habilidades", pol_con_hab),
    ]

    resultados = {}
    rng = np.random.default_rng(semilla)

    for nombre, pol in politicas:
        conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
        pasos_lista = []
        giros_lista = []
        tunel_lista = []
        sprint_lista = []
        recompensas_lista = []

        for _ in range(num_partidas):
            seed_ep = int(rng.integers(0, 100_000_000))
            estado, info = env.reset(seed=seed_ep)
            terminado = False
            truncado = False
            r_acum = 0.0
            giros_ep = 0
            tunel_ep = 0
            sprint_ep = 0

            while not (terminado or truncado):
                if pol is None:
                    accion = int(rng.integers(0, env.num_acciones))
                else:
                    accion = pol.seleccionar_accion(estado)

                estado, r, terminado, truncado, info = env.step(accion)
                r_acum += r

                hab = info.get("habilidad_usada")
                if hab == "tunel":
                    tunel_ep += 1
                elif hab == "sprint":
                    sprint_ep += 1

                if info.get("giro_usado", False):
                    giros_ep += 1

            conteo[info["tipo_de_fin"]] += 1
            pasos_lista.append(info["pasos"])
            giros_lista.append(giros_ep)
            tunel_lista.append(tunel_ep)
            sprint_lista.append(sprint_ep)
            recompensas_lista.append(r_acum)

        pct_salida = (conteo["salida"] / num_partidas) * 100.0
        pct_captura = (conteo["captura"] / num_partidas) * 100.0
        pct_tiempo = (conteo["tiempo_agotado"] / num_partidas) * 100.0
        pasos_med = float(np.mean(pasos_lista))
        giros_med = float(np.mean(giros_lista))
        rec_med = float(np.mean(recompensas_lista))
        tun_med = float(np.mean(tunel_lista))
        spr_med = float(np.mean(sprint_lista))

        resultados[nombre] = {
            "salida_pct": pct_salida,
            "captura_pct": pct_captura,
            "tiempo_agotado_pct": pct_tiempo,
            "pasos_promedio": pasos_med,
            "giros_promedio": giros_med,
            "recompensa_promedio": rec_med,
            "tunel_promedio": tun_med,
            "sprint_promedio": spr_med,
        }

        print(
            f"{nombre:<20} | Salida: {pct_salida:5.2f}% | Captura: {pct_captura:5.2f}% | "
            f"Tiempo agotado: {pct_tiempo:5.2f}% | Pasos: {pasos_med:5.1f} | Recompensa: {rec_med:7.1f} | "
            f"Túnel: {tun_med:.2f} | Sprint: {spr_med:.2f}"
        )

    return resultados


def main():
    print("=" * 80)
    print("FASE 7B: PROGRAMACIÓN DINÁMICA Y EVALUACIÓN INTEGRAL EN NIVEL 1 Y NIVEL 2")
    print("=" * 80)

    # 0. Cargar Nivel 0 de referencia para calcular el valor de las habilidades
    cfg_n0 = cargar_config("reglas.yaml", perfil="nivel0")
    env_n0 = CallesAvenidasEnv(config=cfg_n0)
    hash_n0 = cfg_n0.hash_sha256
    s0_n0 = env_n0._crear_estado_inicial()
    idx_s0_n0 = env_n0.codificar_estado(s0_n0)

    # Cargar referencia congelada de Nivel 0
    ref_n0_path = Path("resultados/referencia") / hash_n0 / "modelo_dp.npz"
    if ref_n0_path.is_file():
        data_n0 = np.load(ref_n0_path)
        v_s0_n0 = float(data_n0["V"][idx_s0_n0])
    else:
        # Calcular si no existe
        res_n0 = ejecutar_dp_completo("nivel0")
        v_s0_n0 = res_n0["v_s0"]

    print(f"\n[REFERENCIA NIVEL 0] Hash: {hash_n0} | V*(s0) = {v_s0_n0:.6f}")

    # 1. DP en Nivel 1 y Nivel 2
    res_n1 = ejecutar_dp_completo("nivel1")
    res_n2 = ejecutar_dp_completo("nivel2")

    # 2. Confirmación de hashes (Item 6)
    print("\n" + "=" * 80)
    print("6. CONFIRMACIÓN DE INDEPENDENCIA DE HASHES")
    print("=" * 80)
    print(f"Hash Nivel 0: {hash_n0}")
    print(f"Hash Nivel 1: {res_n1['hash']}")
    print(f"Hash Nivel 2: {res_n2['hash']}")
    assert res_n1["hash"] != hash_n0, "Error: Hash Nivel 1 idéntico a Nivel 0"
    assert res_n2["hash"] != hash_n0, "Error: Hash Nivel 2 idéntico a Nivel 0"
    assert res_n1["hash"] != res_n2["hash"], "Error: Hash Nivel 1 idéntico a Nivel 2"
    print(">> CONFIRMADO: Los 3 hashes son mutuamente excluyentes y únicos.")

    # 3. Valor marginal de cada habilidad (Item 3)
    print("\n" + "=" * 80)
    print("3. VALOR MARGINAL DE CADA HABILIDAD EN s0")
    print("=" * 80)
    v_s0_n1 = res_n1["v_s0"]
    v_s0_n2 = res_n2["v_s0"]

    delta_v_tunel = v_s0_n1 - v_s0_n0
    delta_v_sprint = v_s0_n2 - v_s0_n1
    delta_v_total = v_s0_n2 - v_s0_n0

    print(f"V*(nivel0, s0) = {v_s0_n0:.6f}")
    print(f"V*(nivel1, s0) = {v_s0_n1:.6f}")
    print(f"V*(nivel2, s0) = {v_s0_n2:.6f}")
    print(f"\nValor marginal del Túnel  [V*(nivel1) - V*(nivel0)]: {delta_v_tunel:+.6f}")
    print(f"Valor marginal del Sprint [V*(nivel2) - V*(nivel1)]: {delta_v_sprint:+.6f}")
    print(f"Valor acumulado ambas     [V*(nivel2) - V*(nivel0)]: {delta_v_total:+.6f}")

    assert delta_v_tunel >= 0.0, f"Error: Valor marginal de túnel negativo ({delta_v_tunel})"
    assert delta_v_sprint >= 0.0, f"Error: Valor marginal de sprint negativo ({delta_v_sprint})"
    print(">> CONFIRMADO: Ambas habilidades aportan valor no negativo (monotonicidad óptima verificada).")

    # 4. Validación en 30 lotes independientes de 10.000 partidas (Item 4)
    print("\n" + "=" * 80)
    print("4. VALIDACIÓN DE V*(s0) VS 30 LOTES DE SIMULACIÓN (SEMILLAS 7000-7029)")
    print("=" * 80)
    val_n1 = validar_lotes_simulacion(
        env=res_n1["env"],
        V_opt=res_n1["V_opt"],
        politica=res_n1["politica_opt"],
        s0_idx=res_n1["s0_idx"],
        semillas_rango=range(7000, 7030),
        partidas_por_lote=10000,
    )

    val_n2 = validar_lotes_simulacion(
        env=res_n2["env"],
        V_opt=res_n2["V_opt"],
        politica=res_n2["politica_opt"],
        s0_idx=res_n2["s0_idx"],
        semillas_rango=range(7000, 7030),
        partidas_por_lote=10000,
    )

    # 5. Calibración de políticas baselines (Item 5)
    print("\n" + "=" * 80)
    print("5. CALIBRACIÓN DE POLÍTICAS DE REFERENCIA (10.000 PARTIDAS POR NIVEL)")
    print("=" * 80)
    calib_n1 = calibrar_politicas_por_nivel("nivel1", num_partidas=10000, semilla=888)
    calib_n2 = calibrar_politicas_por_nivel("nivel2", num_partidas=10000, semilla=999)

    # 6. Consolidación de resultados para el reporte
    resumen_fase7b = {
        "nivel0": {
            "hash": hash_n0,
            "v_s0": v_s0_n0,
        },
        "nivel1": {
            "hash": res_n1["hash"],
            "v_s0": v_s0_n1,
            "iteraciones": res_n1["iteraciones"],
            "tiempo_s": res_n1["tiempo_total_s"],
            "memoria_mb": res_n1["memoria_mb"],
            "delta_v": delta_v_tunel,
            "sim_pi": res_n1["metricas_sim"],
            "validacion_30_lotes": {
                "media_comb": val_n1["media_combinada"],
                "se_comb": val_n1["se_combinado"],
                "z_comb": val_n1["z_combinado"],
                "ic_95": val_n1["ic_95"],
                "lotes_fuera_196": val_n1["lotes_fuera_196"],
            },
            "calibracion": calib_n1,
        },
        "nivel2": {
            "hash": res_n2["hash"],
            "v_s0": v_s0_n2,
            "iteraciones": res_n2["iteraciones"],
            "tiempo_s": res_n2["tiempo_total_s"],
            "memoria_mb": res_n2["memoria_mb"],
            "delta_v": delta_v_sprint,
            "delta_v_total": delta_v_total,
            "sim_pi": res_n2["metricas_sim"],
            "validacion_30_lotes": {
                "media_comb": val_n2["media_combinada"],
                "se_comb": val_n2["se_combinado"],
                "z_comb": val_n2["z_combinado"],
                "ic_95": val_n2["ic_95"],
                "lotes_fuera_196": val_n2["lotes_fuera_196"],
            },
            "calibracion": calib_n2,
        },
    }

    ruta_json = Path("resultados/fase7b_resumen.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(resumen_fase7b, f, indent=2, ensure_ascii=False)
    print(f"\nResumen completo guardado en: {ruta_json}")

    print("\n" + "=" * 80)
    print("FASE 7B FINALIZADA CON ÉXITO")
    print("=" * 80)


if __name__ == "__main__":
    main()

"""
Script de evaluación y calibración sistemática de palancas en reglas.yaml.
Prueba las palancas requeridas por el usuario y genera la tabla comparativa:
- gato.mueve_cada: 2
- gato.prob_movimiento_aleatorio: 0.35 y 0.50
- inicio_gato más lejos de la salida y del ratón
- captura.cruce_de_posiciones: false
- combinaciones de palancas
Objetivo: aleatoria entre 1% y 15%, política manual razonable entre 40% y 80%.
"""

from collections import deque
import copy
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from config import ReglasConfig, cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def precalcular_distancias_salida(env: CallesAvenidasEnv) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], int]]:
    """Calcula las distancias mínimas BFS hacia la salida en los mapas A (0) y B (1)."""
    tablas = {}
    for mapa_idx in [0, 1]:
        dist: Dict[Tuple[int, int], int] = {env.salida: 0}
        cola = deque([(env.salida, 0)])
        while cola:
            act, d = cola.popleft()
            for v in env.obtener_vecinos_legales(act, mapa_idx):
                if v not in dist:
                    dist[v] = d + 1
                    cola.append((v, d + 1))
        tablas[mapa_idx] = dist
    return tablas[0], tablas[1]


def politica_bfs_sin_giro_opt(env: CallesAvenidasEnv, estado: Estado, dist_a: Dict, dist_b: Dict) -> int:
    """Política manual 1: Ir a la salida por BFS en el mapa actual sin girar nunca."""
    dist_mapa = dist_a if estado.mapa == 0 else dist_b
    rm, cm = estado.pos_raton

    mejor_a = None
    mejor_d = float("inf")
    for a, (dr, dc) in env.deltas_accion.items():
        nr, nc = rm + dr, cm + dc
        if env.es_celda_valida(nr, nc) and not env.hay_pared((rm, cm), (nr, nc), estado.mapa):
            d = dist_mapa.get((nr, nc), float("inf"))
            if d < mejor_d:
                mejor_d = d
                mejor_a = a

    if mejor_a is not None:
        return mejor_a
    acciones = [a for a in env.acciones_validas(estado) if a != env.ACCION_GIRAR]
    return acciones[0] if acciones else env.ACCION_ARRIBA


def politica_bfs_con_giro_opt(env: CallesAvenidasEnv, estado: Estado, dist_a: Dict, dist_b: Dict) -> int:
    """Política manual 2: BFS con giro cuando reduce la distancia a la salida."""
    dist_actual = dist_a if estado.mapa == 0 else dist_b
    dist_opuesto = dist_b if estado.mapa == 0 else dist_a
    rm, cm = estado.pos_raton

    d_act = dist_actual.get((rm, cm), float("inf"))

    if estado.cooldown_restante == 0:
        d_op = dist_opuesto.get((rm, cm), float("inf"))
        if d_op < d_act:
            return env.ACCION_GIRAR

    mejor_a = None
    mejor_d = float("inf")
    for a, (dr, dc) in env.deltas_accion.items():
        nr, nc = rm + dr, cm + dc
        if env.es_celda_valida(nr, nc) and not env.hay_pared((rm, cm), (nr, nc), estado.mapa):
            d = dist_actual.get((nr, nc), float("inf"))
            if d < mejor_d:
                mejor_d = d
                mejor_a = a

    if mejor_a is not None:
        return mejor_a
    acciones = [a for a in env.acciones_validas(estado) if a != env.ACCION_GIRAR]
    return acciones[0] if acciones else env.ACCION_ARRIBA


def simular_metricas(env: CallesAvenidasEnv, politica_modo: str, num_partidas: int = 1000, semilla: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(semilla)
    dist_a, dist_b = precalcular_distancias_salida(env)
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_totales = 0

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 10_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False

        while not (terminado or truncado):
            if politica_modo == "aleatoria":
                accion = int(rng.integers(0, env.num_acciones))
            elif politica_modo == "bfs_sin_giro":
                accion = politica_bfs_sin_giro_opt(env, estado, dist_a, dist_b)
            elif politica_modo == "bfs_con_giro":
                accion = politica_bfs_con_giro_opt(env, estado, dist_a, dist_b)
            else:
                raise ValueError(f"Modo no válido: {politica_modo}")

            estado, _, terminado, truncado, info = env.step(accion)

        conteo[info["tipo_de_fin"]] += 1
        pasos_totales += info["pasos"]

    return {
        "salida_pct": (conteo["salida"] / num_partidas) * 100.0,
        "captura_pct": (conteo["captura"] / num_partidas) * 100.0,
        "tiempo_agotado_pct": (conteo["tiempo_agotado"] / num_partidas) * 100.0,
        "pasos_promedio": pasos_totales / num_partidas,
    }


def probar_configuracion(nombre_palanca: str, valor_palanca: str, config_modificada: ReglasConfig) -> Dict[str, Any]:
    env = CallesAvenidasEnv(config=config_modificada)
    res_aleat = simular_metricas(env, "aleatoria", num_partidas=1000, semilla=42)
    res_sin_giro = simular_metricas(env, "bfs_sin_giro", num_partidas=1000, semilla=42)
    res_con_giro = simular_metricas(env, "bfs_con_giro", num_partidas=1000, semilla=42)

    return {
        "palanca": nombre_palanca,
        "valor": valor_palanca,
        "exito_aleatoria": res_aleat["salida_pct"],
        "captura_aleatoria": res_aleat["captura_pct"],
        "exito_bfs_sin_giro": res_sin_giro["salida_pct"],
        "exito_bfs_con_giro": res_con_giro["salida_pct"],
        "captura_bfs_con_giro": res_con_giro["captura_pct"],
        "tiempo_bfs_con_giro": res_con_giro["tiempo_agotado_pct"],
    }


def ejecutar_barrido():
    base_cfg = cargar_config("reglas.yaml")
    resultados = []

    # 0. Configuración actual (Base)
    print("Evaluando Configuración Base...")
    cfg = copy.deepcopy(base_cfg)
    resultados.append(probar_configuracion("Base (reglas.yaml actual)", "mueve=1, prob_rand=0.20, pos=[6,0], cruce=true", cfg))

    # Palanca 1: gato.mueve_cada: 2
    print("Evaluando Palanca: gato.mueve_cada = 2...")
    cfg = copy.deepcopy(base_cfg)
    cfg.gato.mueve_cada = 2
    resultados.append(probar_configuracion("gato.mueve_cada", "2", cfg))

    # Palanca 2a: gato.prob_movimiento_aleatorio: 0.35
    print("Evaluando Palanca: gato.prob_movimiento_aleatorio = 0.35...")
    cfg = copy.deepcopy(base_cfg)
    cfg.gato.prob_movimiento_aleatorio = 0.35
    resultados.append(probar_configuracion("gato.prob_movimiento_aleatorio", "0.35", cfg))

    # Palanca 2b: gato.prob_movimiento_aleatorio: 0.50
    print("Evaluando Palanca: gato.prob_movimiento_aleatorio = 0.50...")
    cfg = copy.deepcopy(base_cfg)
    cfg.gato.prob_movimiento_aleatorio = 0.50
    resultados.append(probar_configuracion("gato.prob_movimiento_aleatorio", "0.50", cfg))

    # Palanca 3: inicio_gato más lejos de la salida y del ratón
    # En 7x7: raton en (0,0), salida en (6,6).
    # Esquinas alternativas: (0, 6)
    print("Evaluando Palanca: inicio_gato = [0, 6]...")
    cfg = copy.deepcopy(base_cfg)
    cfg.tablero.inicio_gato = (0, 6)
    resultados.append(probar_configuracion("inicio_gato", "[0, 6]", cfg))

    # Palanca 4: captura.cruce_de_posiciones: false
    print("Evaluando Palanca: captura.cruce_de_posiciones = false...")
    cfg = copy.deepcopy(base_cfg)
    cfg.captura.cruce_de_posiciones = False
    resultados.append(probar_configuracion("captura.cruce_de_posiciones", "false", cfg))

    # Combinaciones prometedoras para alcanzar el objetivo:
    # Objetivo: Aleatoria entre 1% y 15%, manual entre 40% y 80%.
    print("Evaluando Combinaciones...")

    # Combo A: mueve_cada=2 + prob_rand=0.35
    cfg = copy.deepcopy(base_cfg)
    cfg.gato.mueve_cada = 2
    cfg.gato.prob_movimiento_aleatorio = 0.35
    resultados.append(probar_configuracion("Combo A (mueve=2 + rand=0.35)", "mueve=2, rand=0.35", cfg))

    # Combo B: mueve_cada=2 + cruce=false
    cfg = copy.deepcopy(base_cfg)
    cfg.gato.mueve_cada = 2
    cfg.captura.cruce_de_posiciones = False
    resultados.append(probar_configuracion("Combo B (mueve=2 + cruce=false)", "mueve=2, cruce=false", cfg))

    # Combo C: inicio_gato=[0, 6] + prob_rand=0.35
    cfg = copy.deepcopy(base_cfg)
    cfg.tablero.inicio_gato = (0, 6)
    cfg.gato.prob_movimiento_aleatorio = 0.35
    resultados.append(probar_configuracion("Combo C (inicio=[0,6] + rand=0.35)", "inicio=[0,6], rand=0.35", cfg))

    # Combo D: inicio_gato=[0, 6] + prob_rand=0.50
    cfg = copy.deepcopy(base_cfg)
    cfg.tablero.inicio_gato = (0, 6)
    cfg.gato.prob_movimiento_aleatorio = 0.50
    resultados.append(probar_configuracion("Combo D (inicio=[0,6] + rand=0.50)", "inicio=[0,6], rand=0.50", cfg))

    # Combo E: inicio_gato=[0, 6] + mueve_cada=2
    cfg = copy.deepcopy(base_cfg)
    cfg.tablero.inicio_gato = (0, 6)
    cfg.gato.mueve_cada = 2
    resultados.append(probar_configuracion("Combo E (inicio=[0,6] + mueve=2)", "inicio=[0,6], mueve=2", cfg))

    # Imprimir tabla en consola
    print("\n" + "=" * 115)
    print(f"{'Palanca Probada':<35} | {'Valor':<25} | {'Éxito Aleat':<12} | {'Éxito Sin Giro':<14} | {'Éxito Con Giro':<14}")
    print("=" * 115)
    for r in resultados:
        print(f"{r['palanca']:<35} | {r['valor']:<25} | {r['exito_aleatoria']:>10.2f}% | {r['exito_bfs_sin_giro']:>12.2f}% | {r['exito_bfs_con_giro']:>12.2f}%")
    print("=" * 115)


if __name__ == "__main__":
    ejecutar_barrido()

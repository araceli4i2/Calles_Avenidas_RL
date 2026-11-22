"""
Script de evaluación de políticas de referencia manuales y prueba de palancas en reglas.yaml.
"""

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import ReglasConfig, cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def bfs_distancia_y_mejor_paso(
    pos_origen: Tuple[int, int],
    pos_destino: Tuple[int, int],
    mapa_idx: int,
    env: CallesAvenidasEnv,
) -> Tuple[int, Optional[int]]:
    """
    Calcula mediante BFS la distancia mínima desde pos_origen hasta pos_destino en mapa_idx,
    y la primera acción de movimiento (0..3) que acerca al destino.
    """
    if pos_origen == pos_destino:
        return 0, None

    cola = deque([(pos_destino, 0)])
    distancias: Dict[Tuple[int, int], int] = {pos_destino: 0}

    while cola:
        actual, d = cola.popleft()
        for vecino in env.obtener_vecinos_legales(actual, mapa_idx):
            if vecino not in distancias:
                distancias[vecino] = d + 1
                cola.append((vecino, d + 1))

    dist_origen = distancias.get(pos_origen, float("inf"))
    if dist_origen == float("inf"):
        return float("inf"), None

    # Elegir entre los vecinos legales de pos_origen el que minimice la distancia al destino
    vecinos_origen = env.obtener_vecinos_legales(pos_origen, mapa_idx)
    mejor_dist = float("inf")
    mejor_accion = None

    for a, (dr, dc) in env.deltas_accion.items():
        candidato = (pos_origen[0] + dr, pos_origen[1] + dc)
        if candidato in distancias and distancias[candidato] < mejor_dist:
            mejor_dist = distancias[candidato]
            mejor_accion = a

    return dist_origen, mejor_accion


def politica_bfs_sin_giro(env: CallesAvenidasEnv, estado: Estado) -> int:
    """Política manual 1: Ir a la salida por BFS en el mapa actual, sin girar nunca."""
    _, mejor_accion = bfs_distancia_y_mejor_paso(estado.pos_raton, env.salida, estado.mapa, env)
    if mejor_accion is not None:
        return mejor_accion
    # Si no hay camino (raro), elegir cualquier acción válida de movimiento
    acciones = [a for a in env.acciones_validas(estado) if a != env.ACCION_GIRAR]
    return acciones[0] if acciones else env.ACCION_ARRIBA


def politica_bfs_con_giro(env: CallesAvenidasEnv, estado: Estado) -> int:
    """
    Política manual 2: BFS hacia la salida, girando cuando el mapa alternativo
    reduce la distancia a la salida (y el cooldown lo permite).
    """
    dist_actual, mejor_accion = bfs_distancia_y_mejor_paso(
        estado.pos_raton, env.salida, estado.mapa, env
    )

    if estado.cooldown_restante == 0:
        mapa_opuesto = 1 - estado.mapa
        dist_opuesto, _ = bfs_distancia_y_mejor_paso(
            estado.pos_raton, env.salida, mapa_opuesto, env
        )
        # Si girar reduce la distancia a la salida
        if dist_opuesto < dist_actual:
            return env.ACCION_GIRAR

    if mejor_accion is not None:
        return mejor_accion

    acciones = [a for a in env.acciones_validas(estado) if a != env.ACCION_GIRAR]
    return acciones[0] if acciones else env.ACCION_ARRIBA


def evaluar_politica(
    nombre_politica: str,
    politica_fn,
    env: CallesAvenidasEnv,
    num_partidas: int = 1000,
    semilla: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(semilla)
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_lista = []

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 10_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False

        while not (terminado or truncado):
            if politica_fn is None:
                # Política puramente aleatoria
                accion = int(rng.integers(0, env.num_acciones))
            else:
                accion = politica_fn(env, estado)

            estado, _, terminado, truncado, info = env.step(accion)

        conteo[info["tipo_de_fin"]] += 1
        pasos_lista.append(info["pasos"])

    pct_salida = (conteo["salida"] / num_partidas) * 100.0
    pct_captura = (conteo["captura"] / num_partidas) * 100.0
    pct_tiempo = (conteo["tiempo_agotado"] / num_partidas) * 100.0
    pasos_medios = float(np.mean(pasos_lista))

    print(f"[{nombre_politica}] Salida: {pct_salida:5.2f}% | Captura: {pct_captura:5.2f}% | Tiempo: {pct_tiempo:5.2f}% | Pasos: {pasos_medios:.1f}")

    return {
        "politica": nombre_politica,
        "salida_pct": pct_salida,
        "captura_pct": pct_captura,
        "tiempo_agotado_pct": pct_tiempo,
        "pasos_medios": pasos_medios,
    }


if __name__ == "__main__":
    env = CallesAvenidasEnv(ruta_config="reglas.yaml")
    print("--- Evaluación con reglas.yaml actual ---")
    evaluar_politica("Aleatoria", None, env, 1000)
    evaluar_politica("BFS Sin Giro", politica_bfs_sin_giro, env, 1000)
    evaluar_politica("BFS Con Giro", politica_bfs_con_giro, env, 1000)

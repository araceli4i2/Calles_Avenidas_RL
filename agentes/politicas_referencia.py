"""
Módulo de Políticas de Referencia Manuales (Baselines Heurísticos).
Implementa dos políticas basadas en BFS:
1. 'BFS Sin Giro': Navega hacia la salida por el camino más corto en el mapa actual sin girar nunca.
2. 'BFS Con Giro': Navega hacia la salida por BFS, evaluando si un giro de paredes reduce la distancia mínima a la salida.
"""

from collections import deque
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


class PoliticaBFSSinGiro:
    """
    Política de referencia 1: 'Ir a la salida por BFS en el mapa actual, sin girar nunca'.
    Calcula en cada estado el paso que reduce la distancia hacia la salida en el mapa activo.
    """

    def __init__(self, env: CallesAvenidasEnv):
        self.env = env
        self.salida = env.salida
        self._tablas_distancia: Dict[int, Dict[Tuple[int, int], int]] = self._precalcular_distancias()

    def _precalcular_distancias(self) -> Dict[int, Dict[Tuple[int, int], int]]:
        """Precalcula las distancias mínimas BFS desde todas las celdas a la salida para mapas A y B."""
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
        """Selecciona la mejor acción de movimiento (0..3) sin girar nunca."""
        dist_mapa = self._tablas_distancia[estado.mapa]
        rm, cm = estado.pos_raton

        mejor_accion = None
        mejor_dist = float("inf")

        for a, (dr, dc) in self.env.deltas_accion.items():
            nr, nc = rm + dr, cm + dc
            if self.env.es_celda_valida(nr, nc) and not self.env.hay_pared((rm, cm), (nr, nc), estado.mapa):
                d = dist_mapa.get((nr, nc), float("inf"))
                if d < mejor_dist:
                    mejor_dist = d
                    mejor_accion = a

        if mejor_accion is not None:
            return mejor_accion

        # En caso extremo de no haber camino reductor, elegir cualquier movimiento legal
        acciones_mov = [a for a in self.env.acciones_validas(estado) if a != self.env.ACCION_GIRAR]
        return acciones_mov[0] if acciones_mov else self.env.ACCION_ARRIBA


class PoliticaBFSConGiro:
    """
    Política de referencia 2: 'BFS con giro cuando reduce la distancia a la salida'.
    Compara la distancia actual a la salida contra la distancia en el mapa alternativo.
    Si girar reduce la distancia y el cooldown es 0, acciona GIRAR (acción 4).
    En caso contrario, avanza hacia la salida por el camino BFS más corto.
    """

    def __init__(self, env: CallesAvenidasEnv):
        self.env = env
        self.salida = env.salida
        self._tablas_distancia: Dict[int, Dict[Tuple[int, int], int]] = self._precalcular_distancias()

    def _precalcular_distancias(self) -> Dict[int, Dict[Tuple[int, int], int]]:
        """Precalcula las distancias mínimas BFS desde todas las celdas a la salida para mapas A y B."""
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
        """Selecciona girar si reduce la distancia y cooldown es 0; si no, avanza por BFS."""
        mapa_actual = estado.mapa
        mapa_opuesto = 1 - estado.mapa
        rm, cm = estado.pos_raton

        dist_actual = self._tablas_distancia[mapa_actual].get((rm, cm), float("inf"))

        # Evaluar giro de paredes si el enfriamiento está disponible
        if estado.cooldown_restante == 0:
            dist_opuesto = self._tablas_distancia[mapa_opuesto].get((rm, cm), float("inf"))
            if dist_opuesto < dist_actual:
                return self.env.ACCION_GIRAR

        # Avanzar por el mejor paso BFS en el mapa actual
        mejor_accion = None
        mejor_dist = float("inf")

        for a, (dr, dc) in self.env.deltas_accion.items():
            nr, nc = rm + dr, cm + dc
            if self.env.es_celda_valida(nr, nc) and not self.env.hay_pared((rm, cm), (nr, nc), mapa_actual):
                d = self._tablas_distancia[mapa_actual].get((nr, nc), float("inf"))
                if d < mejor_dist:
                    mejor_dist = d
                    mejor_accion = a

        if mejor_accion is not None:
            return mejor_accion

        acciones_mov = [a for a in self.env.acciones_validas(estado) if a != self.env.ACCION_GIRAR]
        return acciones_mov[0] if acciones_mov else self.env.ACCION_ARRIBA


def evaluar_politicas_referencia(
    env: Optional[CallesAvenidasEnv] = None,
    num_partidas: int = 1000,
    semilla: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Ejecuta la evaluación cuantitativa de las políticas de referencia:
    - Política Aleatoria (Uniforme)
    - BFS Sin Giro
    - BFS Con Giro
    Retorna un diccionario con las tasas de salida, captura y tiempo agotado.
    """
    if env is None:
        config = cargar_config("reglas.yaml")
        env = CallesAvenidasEnv(config=config)

    pol_sin_giro = PoliticaBFSSinGiro(env)
    pol_con_giro = PoliticaBFSConGiro(env)

    politicas = [
        ("Aleatoria", None),
        ("BFS Sin Giro", pol_sin_giro),
        ("BFS Con Giro", pol_con_giro),
    ]

    resultados = {}
    rng = np.random.default_rng(semilla)

    print("=" * 70)
    print(f"EVALUACIÓN DE POLÍTICAS DE REFERENCIA ({num_partidas} PARTIDAS, SEMILLA {semilla})")
    print("=" * 70)

    for nombre, pol in politicas:
        conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
        pasos_lista = []
        recompensas_lista = []

        for _ in range(num_partidas):
            seed_ep = int(rng.integers(0, 10_000_000))
            estado, info = env.reset(seed=seed_ep)
            terminado = False
            truncado = False
            r_acum = 0.0

            while not (terminado or truncado):
                if pol is None:
                    accion = int(rng.integers(0, env.num_acciones))
                else:
                    accion = pol.seleccionar_accion(estado)

                estado, r, terminado, truncado, info = env.step(accion)
                r_acum += r

            conteo[info["tipo_de_fin"]] += 1
            pasos_lista.append(info["pasos"])
            recompensas_lista.append(r_acum)

        pct_salida = (conteo["salida"] / num_partidas) * 100.0
        pct_captura = (conteo["captura"] / num_partidas) * 100.0
        pct_tiempo = (conteo["tiempo_agotado"] / num_partidas) * 100.0
        pasos_med = float(np.mean(pasos_lista))
        rec_med = float(np.mean(recompensas_lista))

        resultados[nombre] = {
            "salida_pct": pct_salida,
            "captura_pct": pct_captura,
            "tiempo_agotado_pct": pct_tiempo,
            "pasos_promedio": pasos_med,
            "recompensa_promedio": rec_med,
        }

        print(
            f"{nombre:<15} | Salida: {pct_salida:5.2f}% | Captura: {pct_captura:5.2f}% | "
            f"Tiempo agotado: {pct_tiempo:5.2f}% | Pasos: {pasos_med:5.1f} | Recompensa: {rec_med:7.1f}"
        )

    print("=" * 70)
    return resultados


if __name__ == "__main__":
    evaluar_politicas_referencia()

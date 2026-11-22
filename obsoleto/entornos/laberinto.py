"""
Módulo del entorno 'Calles y Avenidas' para Aprendizaje por Refuerzo.
Implementa el MDP en cuadrícula dinámica con paredes alternantes A y B,
cooldown de giro de paredes, dinámicas de captura (misma casilla y cruce),
y persecución estocástica/BFS del gato cazador.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from config import ReglasConfig, cargar_config


@dataclass(frozen=True)
class EstadoJuego:
    """Representa el estado observable del juego Calles y Avenidas."""
    raton_fila: int
    raton_col: int
    gato_fila: int
    gato_col: int
    config_paredes: int   # 0 para 'A', 1 para 'B'
    cooldown_giro: int = 0  # Pasos restantes de enfriamiento para girar

    def como_tupla(self) -> Tuple[int, int, int, int, int, int]:
        return (
            self.raton_fila,
            self.raton_col,
            self.gato_fila,
            self.gato_col,
            self.config_paredes,
            self.cooldown_giro,
        )


class EntornoCallesYAvenidas:
    """
    Entorno discreto de simulación del juego Calles y Avenidas.
    Respeta la configuración estricta de 'reglas.yaml' vía 'config.py'.
    """

    ACCION_ARRIBA = 0
    ACCION_ABAJO = 1
    ACCION_IZQUIERDA = 2
    ACCION_DERECHA = 3
    ACCION_GIRAR = 4

    NOMBRES_ACCIONES = ["ARRIBA", "ABAJO", "IZQUIERDA", "DERECHA", "GIRAR_PAREDES"]

    def __init__(self, config: Optional[ReglasConfig] = None, ruta_config: str = "reglas.yaml", perfil: Optional[str] = None):
        if config is None:
            self.config = cargar_config(ruta_config, perfil=perfil)
        else:
            self.config = config

        self.tamano = self.config.tablero.tamano
        self.filas = self.tamano
        self.columnas = self.tamano

        # Paredes indexadas por configuración (0: A, 1: B)
        self.paredes: Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = {
            0: set(self.config.tablero.mapas.get("A", [])),
            1: set(self.config.tablero.mapas.get("B", [])),
        }

        # Desplazamientos espaciales de las acciones de movimiento
        self.deltas_accion = {
            self.ACCION_ARRIBA: (-1, 0),
            self.ACCION_ABAJO: (1, 0),
            self.ACCION_IZQUIERDA: (0, -1),
            self.ACCION_DERECHA: (0, 1),
        }

        self.num_acciones = len(self.NOMBRES_ACCIONES)
        # Espacio de estados base: filas * cols * filas * cols * 2 configs * (cooldown_max + 1)
        self.cooldown_max = self.config.giro.cooldown
        self.num_estados = self.filas * self.columnas * self.filas * self.columnas * 2 * (self.cooldown_max + 1)
        self._cache_dist_gato: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], List[Tuple[float, Tuple[int, int]]]] = {}

        primera_semilla = self.config.experimento.semillas[0] if self.config.experimento.semillas else 42
        self.rng = np.random.default_rng(primera_semilla)
        self.estado_actual: EstadoJuego = self._crear_estado_inicial()
        self.pasos_actuales: int = 0

    def _crear_estado_inicial(self) -> EstadoJuego:
        return EstadoJuego(
            raton_fila=self.config.tablero.inicio_raton[0],
            raton_col=self.config.tablero.inicio_raton[1],
            gato_fila=self.config.tablero.inicio_gato[0],
            gato_col=self.config.tablero.inicio_gato[1],
            config_paredes=0,  # Comienza en A
            cooldown_giro=0,   # Disponible para girar
        )

    def fijar_semilla(self, semilla: int) -> None:
        """Reinicia el generador de números pseudoaleatorios."""
        self.rng = np.random.default_rng(semilla)

    def estado_a_indice(self, estado: EstadoJuego) -> int:
        """Convierte una tupla de estado en un índice entero único."""
        rm, cm, rg, cg, w, cd = estado.como_tupla()
        return (
            (((rm * self.columnas + cm) * self.filas + rg) * self.columnas + cg) * 2 + w
        ) * (self.cooldown_max + 1) + cd

    def indice_a_estado(self, indice: int) -> EstadoJuego:
        """Convierte un índice entero en un EstadoJuego."""
        cd = indice % (self.cooldown_max + 1)
        resto = indice // (self.cooldown_max + 1)
        w = resto % 2
        resto = resto // 2
        cg = resto % self.columnas
        resto = resto // self.columnas
        rg = resto % self.filas
        resto = resto // self.filas
        cm = resto % self.columnas
        rm = resto // self.columnas
        return EstadoJuego(rm, cm, rg, cg, w, cd)

    def es_celda_valida(self, fila: int, col: int) -> bool:
        """Verifica si la celda se encuentra dentro de los límites del tablero."""
        return 0 <= fila < self.filas and 0 <= col < self.columnas

    def hay_pared(self, c1: Tuple[int, int], c2: Tuple[int, int], config_paredes: int) -> bool:
        """Verifica si existe un muro entre dos celdas adyacentes en la configuración dada."""
        par_canonico = (min(c1, c2), max(c1, c2))
        return par_canonico in self.paredes[config_paredes]

    def reset(self, seed: Optional[int] = None) -> Tuple[EstadoJuego, Dict[str, Any]]:
        """Reinicia el entorno a su estado inicial."""
        if seed is not None:
            self.fijar_semilla(seed)
        self.estado_actual = self._crear_estado_inicial()
        self.pasos_actuales = 0
        info = {
            "pasos": self.pasos_actuales,
            "salida": self.config.tablero.salida,
            "victoria": False,
            "derrota": False,
            "motivo_terminacion": "inicio",
            "hash_config": self.config.hash_sha256,
        }
        return self.estado_actual, info

    def obtener_vecinos_legales(self, pos: Tuple[int, int], config_paredes: int) -> List[Tuple[int, int]]:
        """Retorna las celdas adyacentes accesibles desde una posición dada sin atravesar muros."""
        r, c = pos
        vecinos: List[Tuple[int, int]] = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if self.es_celda_valida(nr, nc):
                if not self.hay_pared((r, c), (nr, nc), config_paredes):
                    vecinos.append((nr, nc))
        return vecinos

    def _calcular_paso_gato_bfs(
        self, pos_gato: Tuple[int, int], pos_raton: Tuple[int, int], config_paredes: int
    ) -> List[Tuple[int, int]]:
        """
        Encuentra el o los siguientes pasos óptimos para el gato usando BFS sobre el mapa actual.
        Retorna la lista de mejores celdas adyacentes que minimizan la distancia al ratón.
        """
        if pos_gato == pos_raton:
            return [pos_gato]

        vecinos_gato = self.obtener_vecinos_legales(pos_gato, config_paredes)
        if not vecinos_gato:
            return [pos_gato]

        # BFS desde pos_raton hacia atrás para obtener distancias mínimas
        cola = deque([(pos_raton, 0)])
        distancias: Dict[Tuple[int, int], int] = {pos_raton: 0}

        while cola:
            actual, d = cola.popleft()
            for vecino in self.obtener_vecinos_legales(actual, config_paredes):
                if vecino not in distancias:
                    distancias[vecino] = d + 1
                    cola.append((vecino, d + 1))

        # Determinar cuáles vecinos del gato reducen la distancia según BFS
        dist_vecinos = [distancias.get(v, float("inf")) for v in vecinos_gato]
        min_d = min(dist_vecinos)

        if min_d == float("inf"):
            # Si el ratón no es alcanzable por muros, aproximar por distancia Manhattan
            dist_man = [abs(v[0] - pos_raton[0]) + abs(v[1] - pos_raton[1]) for v in vecinos_gato]
            min_m = min(dist_man)
            return [v for v, dm in zip(vecinos_gato, dist_man) if dm == min_m]

        return [v for v, dv in zip(vecinos_gato, dist_vecinos) if dv == min_d]

    def _calcular_distribucion_gato(
        self, pos_gato: Tuple[int, int], pos_raton: Tuple[int, int], config_paredes: int
    ) -> List[Tuple[float, Tuple[int, int]]]:
        """Calcula la distribución de probabilidad estocástica de la siguiente posición del gato con memoización."""
        clave_cache = (pos_gato, pos_raton, config_paredes)
        if clave_cache in self._cache_dist_gato:
            return self._cache_dist_gato[clave_cache]

        vecinos = self.obtener_vecinos_legales(pos_gato, config_paredes)
        if not vecinos:
            res = [(1.0, pos_gato)]
            self._cache_dist_gato[clave_cache] = res
            return res

        prob_aleatoria = self.config.gato.prob_movimiento_aleatorio
        prob_bfs = 1.0 - prob_aleatoria

        mejores_vecinos = self._calcular_paso_gato_bfs(pos_gato, pos_raton, config_paredes)

        p_bfs_cada_uno = prob_bfs / len(mejores_vecinos)
        p_rand_cada_uno = prob_aleatoria / len(vecinos)

        distribucion: Dict[Tuple[int, int], float] = {v: 0.0 for v in vecinos}
        for v in vecinos:
            distribucion[v] += p_rand_cada_uno
        for v in mejores_vecinos:
            distribucion[v] += p_bfs_cada_uno

        res = [(prob, v) for v, prob in distribucion.items()]
        self._cache_dist_gato[clave_cache] = res
        return res

    def obtener_distribucion_transicion(
        self, estado: EstadoJuego, accion: int
    ) -> List[Tuple[float, EstadoJuego, float, bool]]:
        """
        Calcula la distribución analítica P(s' | s, a) y recompensas para DP.
        Retorna: Lista de (probabilidad, siguiente_estado, recompensa, terminado).
        """
        rm, cm, rg, cg, w, cd = estado.como_tupla()
        pos_salida = self.config.tablero.salida
        pos_raton_inicial = (rm, cm)
        pos_gato_inicial = (rg, cg)

        if pos_raton_inicial == pos_salida or pos_raton_inicial == pos_gato_inicial:
            return [(1.0, estado, 0.0, True)]

        # 1. Turno del ratón
        nuevo_rm, nuevo_cm = rm, cm
        nuevo_w = w
        nuevo_cd = max(0, cd - 1)
        recompensa_paso = self.config.recompensas.paso

        if accion == self.ACCION_GIRAR:
            if cd == 0:
                nuevo_w = 1 - w
                nuevo_cd = self.cooldown_max
                recompensa_paso = self.config.giro.costo
            else:
                # Intento de giro con cooldown activo
                recompensa_paso = self.config.recompensas.choque_pared
        elif accion in self.deltas_accion:
            dr, dc = self.deltas_accion[accion]
            dest_r, dest_c = rm + dr, cm + dc
            if not self.es_celda_valida(dest_r, dest_c) or self.hay_pared((rm, cm), (dest_r, dest_c), w):
                recompensa_paso = self.config.recompensas.choque_pared
                nuevo_rm, nuevo_cm = rm, cm
            else:
                nuevo_rm, nuevo_cm = dest_r, dest_c
        else:
            raise ValueError(f"Acción inválida: {accion}")

        nueva_pos_raton = (nuevo_rm, nuevo_cm)

        # Chequeo 1: Salida
        if nueva_pos_raton == pos_salida:
            sig = EstadoJuego(nuevo_rm, nuevo_cm, rg, cg, nuevo_w, nuevo_cd)
            return [(1.0, sig, self.config.recompensas.salida, True)]

        # Chequeo 2: Captura en misma casilla en turno del ratón
        if self.config.captura.misma_casilla and nueva_pos_raton == pos_gato_inicial:
            sig = EstadoJuego(nuevo_rm, nuevo_cm, rg, cg, nuevo_w, nuevo_cd)
            return [(1.0, sig, self.config.recompensas.captura, True)]

        # 2. Turno del gato
        dist_gato = self._calcular_distribucion_gato(pos_gato_inicial, nueva_pos_raton, nuevo_w)

        resultados: List[Tuple[float, EstadoJuego, float, bool]] = []
        for prob_gato, (nuevo_rg, nuevo_cg) in dist_gato:
            nueva_pos_gato = (nuevo_rg, nuevo_cg)

            # Chequeo de captura por cruce de posiciones
            cruce = (
                self.config.captura.cruce_de_posiciones
                and nueva_pos_raton == pos_gato_inicial
                and nueva_pos_gato == pos_raton_inicial
            )
            misma = self.config.captura.misma_casilla and (nueva_pos_gato == nueva_pos_raton)

            if cruce or misma:
                sig = EstadoJuego(nuevo_rm, nuevo_cm, nuevo_rg, nuevo_cg, nuevo_w, nuevo_cd)
                resultados.append((prob_gato, sig, self.config.recompensas.captura, True))
            else:
                sig = EstadoJuego(nuevo_rm, nuevo_cm, nuevo_rg, nuevo_cg, nuevo_w, nuevo_cd)
                resultados.append((prob_gato, sig, recompensa_paso, False))

        return resultados

    def step(self, accion: int) -> Tuple[EstadoJuego, float, bool, bool, Dict[str, Any]]:
        """
        Ejecuta un paso en el entorno.
        Retorna: (siguiente_estado, recompensa, terminado, truncado, info)
        """
        self.pasos_actuales += 1
        distribucion = self.obtener_distribucion_transicion(self.estado_actual, accion)

        probabilidades = [d[0] for d in distribucion]
        indice_elegido = self.rng.choice(len(distribucion), p=probabilidades)

        _, siguiente_estado, recompensa, terminado = distribucion[indice_elegido]
        self.estado_actual = siguiente_estado

        truncado = False
        pos_salida = self.config.tablero.salida
        rm, cm, rg, cg, _, _ = siguiente_estado.como_tupla()

        victoria = (rm, cm) == pos_salida
        derrota = terminado and not victoria

        if not terminado and self.pasos_actuales >= self.config.limite_pasos:
            truncado = True
            recompensa += self.config.recompensas.tiempo_agotado

        info = {
            "pasos": self.pasos_actuales,
            "victoria": victoria,
            "derrota": derrota,
            "truncado": truncado,
            "motivo_terminacion": "salida" if victoria else ("captura" if derrota else ("tiempo_agotado" if truncado else "en_curso")),
        }

        return self.estado_actual, recompensa, terminado, truncado, info

    def render_ascii(self) -> str:
        """Genera una representación visual en ASCII del laberinto."""
        rm, cm, rg, cg, w, cd = self.estado_actual.como_tupla()
        config_nombre = "Calles (A)" if w == 0 else "Avenidas (B)"
        salida = [f"--- Tablero Calles y Avenidas [{config_nombre}] Cooldown: {cd} Paso: {self.pasos_actuales} ---"]

        for r in range(self.filas):
            fila_str = ""
            for c in range(self.columnas):
                if (r, c) == (rm, cm) and (r, c) == (rg, cg):
                    simbolo = "💥"
                elif (r, c) == (rm, cm):
                    simbolo = "🐭"
                elif (r, c) == (rg, cg):
                    simbolo = "🐱"
                elif (r, c) == self.config.tablero.salida:
                    simbolo = "🧀"
                else:
                    simbolo = " ·"
                fila_str += simbolo + " "
            salida.append(fila_str)
        return "\n".join(salida)

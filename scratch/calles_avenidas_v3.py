"""
Módulo del entorno 'Calles y Avenidas' para Aprendizaje por Refuerzo.
Implementa el entorno CallesAvenidasEnv con interfaz estándar Gymnasium:
reset(seed), step(accion) -> (estado, recompensa, terminado, truncado, info).

Todas las reglas, recompensas, dimensiones y parámetros se obtienen exclusivamente
de reglas.yaml a través del módulo config.py.
"""

from collections import deque, namedtuple
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from config import ReglasConfig, cargar_config


class Estado(namedtuple("Estado", ["pos_raton", "pos_gato", "mapa", "cooldown_restante"])):
    """
    Representa el estado observable discreto del juego Calles y Avenidas:
    - pos_raton: (fila, col) de la posición del ratón.
    - pos_gato: (fila, col) de la posición del gato.
    - mapa: 0 para configuración 'A', 1 para configuración 'B'.
    - cooldown_restante: pasos restantes que debe esperar el ratón antes de volver a girar.
    Soporta instanciación con 4 argumentos o 6 argumentos (rm, cm, rg, cg, w, cd).
    """

    def __new__(cls, *args, **kwargs):
        if len(args) == 6:
            rm, cm, rg, cg, w, cd = args
            return super().__new__(cls, pos_raton=(rm, cm), pos_gato=(rg, cg), mapa=int(w), cooldown_restante=int(cd))
        return super().__new__(cls, *args, **kwargs)

    @property
    def raton_fila(self) -> int:
        return self.pos_raton[0]

    @property
    def raton_col(self) -> int:
        return self.pos_raton[1]

    @property
    def gato_fila(self) -> int:
        return self.pos_gato[0]

    @property
    def gato_col(self) -> int:
        return self.pos_gato[1]

    @property
    def config_paredes(self) -> int:
        return self.mapa

    @property
    def cooldown_giro(self) -> int:
        return self.cooldown_restante

    @property
    def nombre_mapa(self) -> str:
        return "A" if self.mapa == 0 else "B"

    def como_tupla(self) -> Tuple[int, int, int, int, int, int]:
        return (
            self.raton_fila,
            self.raton_col,
            self.gato_fila,
            self.gato_col,
            self.mapa,
            self.cooldown_restante,
        )


class CallesAvenidasEnv:
    """
    Entorno discreto de simulación del juego 'Calles y Avenidas'.
    Compatible con la interfaz de Gymnasium:
    - reset(seed=None) -> (estado, info)
    - step(accion) -> (siguiente_estado, recompensa, terminado, truncado, info)
    """

    # Definición de acciones canónicas
    ACCION_ARRIBA: int = 0
    ACCION_ABAJO: int = 1
    ACCION_IZQUIERDA: int = 2
    ACCION_DERECHA: int = 3
    ACCION_GIRAR: int = 4

    NOMBRES_ACCIONES: List[str] = ["arriba", "abajo", "izquierda", "derecha", "girar"]

    def __init__(
        self,
        config: Optional[ReglasConfig] = None,
        ruta_config: str = "reglas.yaml",
        perfil: Optional[str] = None,
    ):
        """
        Inicializa el entorno cargando todas las reglas desde reglas.yaml.
        """
        if config is None:
            self.config = cargar_config(ruta_config, perfil=perfil)
        else:
            self.config = config

        # Dimensiones y posiciones
        self.tamano: int = self.config.tablero.tamano
        self.filas: int = self.tamano
        self.columnas: int = self.tamano

        self.inicio_raton: Tuple[int, int] = (
            self.config.tablero.inicio_raton[0],
            self.config.tablero.inicio_raton[1],
        )
        self.inicio_gato: Tuple[int, int] = (
            self.config.tablero.inicio_gato[0],
            self.config.tablero.inicio_gato[1],
        )
        self.salida: Tuple[int, int] = (
            self.config.tablero.salida[0],
            self.config.tablero.salida[1],
        )

        # Muros representados como conjuntos de aristas canónicas (min_celda, max_celda)
        # 0: Mapa A, 1: Mapa B
        self.paredes: Dict[int, Set[Tuple[Tuple[int, int], Tuple[int, int]]]] = {
            0: set(self.config.tablero.mapas.get("A", [])),
            1: set(self.config.tablero.mapas.get("B", [])),
        }

        # Desplazamientos espaciales para las acciones de movimiento
        self.deltas_accion: Dict[int, Tuple[int, int]] = {
            self.ACCION_ARRIBA: (-1, 0),
            self.ACCION_ABAJO: (1, 0),
            self.ACCION_IZQUIERDA: (0, -1),
            self.ACCION_DERECHA: (0, 1),
        }

        self.num_acciones: int = len(self.NOMBRES_ACCIONES)
        self.cooldown_max: int = self.config.giro.cooldown

        # Total de estados discretos: N x N x N x N x 2 x (cooldown_max + 1)
        self.num_estados: int = (
            self.filas * self.columnas * self.filas * self.columnas * 2 * (self.cooldown_max + 1)
        )

        # Generador de números aleatorios reproducible
        primera_semilla = (
            self.config.experimento.semillas[0]
            if self.config.experimento.semillas
            else 42
        )
        self.rng: np.random.Generator = np.random.default_rng(primera_semilla)

        # Memoización de la distribución de movimientos del gato: (pos_gato, pos_raton, mapa) -> [(prob, pos)]
        self._cache_distribucion_gato: Dict[
            Tuple[Tuple[int, int], Tuple[int, int], int], List[Tuple[float, Tuple[int, int]]]
        ] = {}

        # Estado dinámico del episodio
        self.estado_actual: Estado = self._crear_estado_inicial()
        self.pasos_actuales: int = 0

    def _crear_estado_inicial(self) -> Estado:
        """Crea el estado inicial del episodio según reglas.yaml."""
        return Estado(
            pos_raton=self.inicio_raton,
            pos_gato=self.inicio_gato,
            mapa=0,  # Inicia en mapa A
            cooldown_restante=0,  # Disponible para girar inmediatamente
        )

    def es_celda_valida(self, fila: int, col: int) -> bool:
        """Verifica si la coordenada se encuentra dentro de los límites del tablero."""
        return 0 <= fila < self.filas and 0 <= col < self.columnas

    def hay_pared(self, c1: Tuple[int, int], c2: Tuple[int, int], mapa: int) -> bool:
        """Verifica si existe un muro entre dos celdas adyacentes en el mapa actual."""
        par_canonico = (min(c1, c2), max(c1, c2))
        return par_canonico in self.paredes[mapa]

    def obtener_vecinos_legales(self, pos: Tuple[int, int], mapa: int) -> List[Tuple[int, int]]:
        """Retorna las celdas adyacentes alcanzables desde una posición sin atravesar paredes ni límites."""
        r, c = pos
        vecinos: List[Tuple[int, int]] = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if self.es_celda_valida(nr, nc) and not self.hay_pared((r, c), (nr, nc), mapa):
                vecinos.append((nr, nc))
        return vecinos

    def codificar_estado(self, estado: Union[Estado, Tuple, int]) -> int:
        """
        Codifica un estado a un índice entero único en el rango [0, num_estados - 1].
        Soporta Estado, tupla de 4 ((rm, cm), (rg, cg), mapa, cd) o tupla de 6.
        """
        if isinstance(estado, (int, np.integer)):
            if not (0 <= estado < self.num_estados):
                raise ValueError(f"Índice de estado {estado} fuera del rango [0, {self.num_estados - 1}].")
            return int(estado)

        if hasattr(estado, "pos_raton") and hasattr(estado, "pos_gato"):
            rm, cm = estado.pos_raton
            rg, cg = estado.pos_gato
            w = estado.mapa
            cd = estado.cooldown_restante
        elif len(estado) == 4:
            pos_r, pos_g, w, cd = estado
            rm, cm = pos_r[0], pos_r[1]
            rg, cg = pos_g[0], pos_g[1]
        elif len(estado) == 6:
            rm, cm, rg, cg, w, cd = estado
        else:
            raise ValueError(f"Formato de estado no reconocido: {estado}")

        # Normalizar mapa (admite 'A' -> 0, 'B' -> 1)
        if isinstance(w, str):
            w = 0 if w.upper() == "A" else 1

        return int(
            ((((rm * self.columnas + cm) * self.filas + rg) * self.columnas + cg) * 2 + w)
            * (self.cooldown_max + 1)
            + cd
        )

    def decodificar_estado(self, indice: int) -> Estado:
        """
        Decodifica un índice entero en un objeto Estado:
        Estado(pos_raton=(rm, cm), pos_gato=(rg, cg), mapa=w, cooldown_restante=cd).
        """
        if not (0 <= indice < self.num_estados):
            raise ValueError(f"Índice {indice} fuera de rango [0, {self.num_estados - 1}].")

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

        return Estado(
            pos_raton=(rm, cm),
            pos_gato=(rg, cg),
            mapa=w,
            cooldown_restante=cd,
        )

    # Alias de compatibilidad con versiones anteriores
    estado_a_indice = codificar_estado
    indice_a_estado = decodificar_estado

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Estado, Dict[str, Any]]:
        """
        Reinicia el entorno al estado inicial fijando la semilla aleatoria si se especifica.
        Retorna (estado, info).
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.estado_actual = self._crear_estado_inicial()
        self.pasos_actuales = 0

        info = {
            "pasos": 0,
            "giro_usado": False,
            "choque": False,
            "distancia_al_gato": abs(self.inicio_raton[0] - self.inicio_gato[0])
            + abs(self.inicio_raton[1] - self.inicio_gato[1]),
            "tipo_de_fin": "en_curso",
            "salida": self.salida,
            "victoria": False,
            "derrota": False,
            "truncado": False,
            "hash_config": self.config.hash_sha256,
        }
        return self.estado_actual, info

    def acciones_validas(self, estado: Optional[Union[Estado, Tuple, int]] = None) -> List[int]:
        """
        Retorna la lista de acciones válidas para el agente en el estado dado:
        - Movimientos (0, 1, 2, 3): válidos si no hay pared ni límite de tablero en esa dirección.
        - Giro (4): válido únicamente si cooldown_restante == 0.
        """
        if estado is None:
            est = self.estado_actual
        elif isinstance(estado, (int, np.integer)):
            est = self.decodificar_estado(int(estado))
        elif not isinstance(estado, Estado):
            est = self.decodificar_estado(self.codificar_estado(estado))
        else:
            est = estado

        acciones: List[int] = []
        rm, cm = est.pos_raton
        mapa = est.mapa

        # Comprobar movimientos direccionales
        for a, (dr, dc) in self.deltas_accion.items():
            nr, nc = rm + dr, cm + dc
            if self.es_celda_valida(nr, nc) and not self.hay_pared((rm, cm), (nr, nc), mapa):
                acciones.append(a)

        # Comprobar giro de paredes
        if est.cooldown_restante == 0:
            acciones.append(self.ACCION_GIRAR)

        return sorted(acciones)

    def _calcular_pasos_bfs_gato(
        self, pos_gato: Tuple[int, int], pos_raton: Tuple[int, int], mapa: int
    ) -> List[Tuple[int, int]]:
        """
        Encuentra mediante BFS en el mapa actual las celdas adyacentes del gato que minimizan
        la distancia al ratón.
        """
        if pos_gato == pos_raton:
            return [pos_gato]

        vecinos = self.obtener_vecinos_legales(pos_gato, mapa)
        if not vecinos:
            return [pos_gato]

        cola = deque([(pos_raton, 0)])
        distancias: Dict[Tuple[int, int], int] = {pos_raton: 0}

        while cola:
            actual, d = cola.popleft()
            for v in self.obtener_vecinos_legales(actual, mapa):
                if v not in distancias:
                    distancias[v] = d + 1
                    cola.append((v, d + 1))

        dist_vecinos = [distancias.get(v, float("inf")) for v in vecinos]
        min_d = min(dist_vecinos)

        if min_d == float("inf"):
            # Si el camino está bloqueado por paredes, aproxima por distancia Manhattan
            dist_man = [abs(v[0] - pos_raton[0]) + abs(v[1] - pos_raton[1]) for v in vecinos]
            min_m = min(dist_man)
            return [v for v, dm in zip(vecinos, dist_man) if dm == min_m]

        return [v for v, dv in zip(vecinos, dist_vecinos) if dv == min_d]

    def _calcular_distribucion_gato(
        self, pos_gato: Tuple[int, int], pos_raton: Tuple[int, int], mapa: int
    ) -> List[Tuple[float, Tuple[int, int]]]:
        """
        Calcula y memoiza la distribución estocástica de movimiento del gato según su política:
        (1 - prob_aleatoria) hacia el camino óptimo BFS y prob_aleatoria distribuida uniformemente.
        """
        clave = (pos_gato, pos_raton, mapa)
        if clave in self._cache_distribucion_gato:
            return self._cache_distribucion_gato[clave]

        vecinos = self.obtener_vecinos_legales(pos_gato, mapa)
        if not vecinos:
            resultado = [(1.0, pos_gato)]
            self._cache_distribucion_gato[clave] = resultado
            return resultado

        prob_aleatoria = self.config.gato.prob_movimiento_aleatorio
        prob_bfs = 1.0 - prob_aleatoria

        mejores_pasos = self._calcular_pasos_bfs_gato(pos_gato, pos_raton, mapa)

        p_bfs_individual = prob_bfs / len(mejores_pasos)
        p_rand_individual = prob_aleatoria / len(vecinos)

        distribucion: Dict[Tuple[int, int], float] = {v: 0.0 for v in vecinos}
        for v in vecinos:
            distribucion[v] += p_rand_individual
        for v in mejores_pasos:
            distribucion[v] += p_bfs_individual

        resultado = [(prob, v) for v, prob in distribucion.items()]
        self._cache_distribucion_gato[clave] = resultado
        return resultado

    def modelo_transicion(
        self, estado: Union[Estado, Tuple, int], accion: int
    ) -> List[Tuple[float, Estado, float, bool]]:
        """
        Modelo analítico exacto de transición P(s' | s, a) y recompensas para Programación Dinámica.
        Retorna: Lista de tuplas (probabilidad, siguiente_estado, recompensa, terminado).
        """
        if isinstance(estado, (int, np.integer)):
            est = self.decodificar_estado(int(estado))
        elif not isinstance(estado, Estado):
            est = self.decodificar_estado(self.codificar_estado(estado))
        else:
            est = estado

        rm, cm = est.pos_raton
        rg, cg = est.pos_gato
        w = est.mapa
        cd = est.cooldown_restante

        pos_raton_inicial = (rm, cm)
        pos_gato_inicial = (rg, cg)

        # Si el estado ya es terminal, permanece invariante
        if pos_raton_inicial == self.salida or pos_raton_inicial == pos_gato_inicial:
            return [(1.0, est, 0.0, True)]

        # ----------------------------------------------------
        # 1. Turno del Ratón
        # ----------------------------------------------------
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
                # Intento de girar con cooldown activo: penalización de choque
                recompensa_paso = self.config.recompensas.choque_pared
        elif accion in self.deltas_accion:
            dr, dc = self.deltas_accion[accion]
            dest_r, dest_c = rm + dr, cm + dc
            if not self.es_celda_valida(dest_r, dest_c) or self.hay_pared((rm, cm), (dest_r, dest_c), w):
                # Choque contra pared o límite del tablero
                recompensa_paso = self.config.recompensas.choque_pared
                nuevo_rm, nuevo_cm = rm, cm
            else:
                nuevo_rm, nuevo_cm = dest_r, dest_c
        else:
            raise ValueError(f"Acción inválida {accion}. Debe ser 0, 1, 2, 3 o 4.")

        nueva_pos_raton = (nuevo_rm, nuevo_cm)

        # Chequeo 1: Ratón llega a la salida -> Victoria inmediata (el gato no mueve)
        if nueva_pos_raton == self.salida:
            sig = Estado(nueva_pos_raton, pos_gato_inicial, nuevo_w, nuevo_cd)
            return [(1.0, sig, self.config.recompensas.salida, True)]

        # Chequeo 2: Ratón camina hacia la casilla del gato -> Derrota inmediata
        if self.config.captura.misma_casilla and nueva_pos_raton == pos_gato_inicial:
            sig = Estado(nueva_pos_raton, pos_gato_inicial, nuevo_w, nuevo_cd)
            return [(1.0, sig, self.config.recompensas.captura, True)]

        # ----------------------------------------------------
        # 2. Turno del Gato (en el mapa actual tras acción del ratón)
        # ----------------------------------------------------
        dist_gato_raw = self._calcular_distribucion_gato(pos_gato_inicial, nueva_pos_raton, nuevo_w)

        # Respetar la frecuencia de movimiento del gato (mueve_cada)
        mueve_cada = getattr(self.config.gato, "mueve_cada", 1)
        p_mueve = 1.0 / float(mueve_cada) if mueve_cada >= 1 else 1.0

        if p_mueve >= 1.0:
            dist_gato = dist_gato_raw
        else:
            # Con probabilidad (1 - p_mueve) el gato no se desplaza en este paso
            dict_gato: Dict[Tuple[int, int], float] = {pos_gato_inicial: 1.0 - p_mueve}
            for prob_g, pos_g in dist_gato_raw:
                dict_gato[pos_g] = dict_gato.get(pos_g, 0.0) + prob_g * p_mueve
            dist_gato = [(prob, pos) for pos, prob in dict_gato.items() if prob > 0.0]

        transiciones: List[Tuple[float, Estado, float, bool]] = []
        for prob_gato, nueva_pos_gato in dist_gato:
            # Captura por cruce de posiciones (intercambio simultáneo de casillas adyacentes)
            cruce = (
                self.config.captura.cruce_de_posiciones
                and (nueva_pos_raton == pos_gato_inicial)
                and (nueva_pos_gato == pos_raton_inicial)
            )
            # Captura por coincidencia en la misma casilla
            misma = self.config.captura.misma_casilla and (nueva_pos_gato == nueva_pos_raton)

            if cruce or misma:
                sig = Estado(nueva_pos_raton, nueva_pos_gato, nuevo_w, nuevo_cd)
                transiciones.append((prob_gato, sig, self.config.recompensas.captura, True))
            else:
                sig = Estado(nueva_pos_raton, nueva_pos_gato, nuevo_w, nuevo_cd)
                transiciones.append((prob_gato, sig, recompensa_paso, False))

        return transiciones

    # Alias de compatibilidad
    obtener_distribucion_transicion = modelo_transicion

    def step(self, accion: int) -> Tuple[Estado, float, bool, bool, Dict[str, Any]]:
        """
        Ejecuta un paso en el entorno según la acción elegida por el ratón.
        Retorna: (siguiente_estado, recompensa, terminado, truncado, info)
        """
        self.pasos_actuales += 1
        distribucion = self.modelo_transicion(self.estado_actual, accion)

        # Muestreo estocástico del siguiente estado según la distribución de transición
        probabilidades = [d[0] for d in distribucion]
        indice_elegido = self.rng.choice(len(distribucion), p=probabilidades)

        _, siguiente_estado, recompensa, terminado = distribucion[indice_elegido]

        # Detección de eventos para info
        giro_usado = (
            accion == self.ACCION_GIRAR and self.estado_actual.cooldown_restante == 0
        )
        if accion == self.ACCION_GIRAR:
            choque = self.estado_actual.cooldown_restante > 0
        elif accion in self.deltas_accion:
            choque = (
                siguiente_estado.pos_raton == self.estado_actual.pos_raton
                and siguiente_estado.pos_raton != self.salida
            )
        else:
            choque = False

        self.estado_actual = siguiente_estado

        # Evaluación de finalización del episodio
        victoria = siguiente_estado.pos_raton == self.salida
        derrota = terminado and not victoria
        truncado = False

        if not terminado and self.pasos_actuales >= self.config.limite_pasos:
            truncado = True
            recompensa += self.config.recompensas.tiempo_agotado

        if victoria:
            tipo_de_fin = "salida"
        elif derrota:
            tipo_de_fin = "captura"
        elif truncado:
            tipo_de_fin = "tiempo_agotado"
        else:
            tipo_de_fin = "en_curso"

        distancia_manhattan = abs(
            siguiente_estado.raton_fila - siguiente_estado.gato_fila
        ) + abs(siguiente_estado.raton_col - siguiente_estado.gato_col)

        info = {
            "pasos": self.pasos_actuales,
            "giro_usado": giro_usado,
            "choque": choque,
            "distancia_al_gato": distancia_manhattan,
            "tipo_de_fin": tipo_de_fin,
            "salida": self.salida,
            "victoria": victoria,
            "derrota": derrota,
            "truncado": truncado,
            "hash_config": self.config.hash_sha256,
        }

        return self.estado_actual, recompensa, terminado, truncado, info

    def render(
        self, modo: str = "human", ruta_guardado: Optional[str] = None
    ) -> Optional[str]:
        """
        Dibuja el tablero con las paredes del mapa actual, el ratón, el gato y la salida.
        Soporta modo="human", modo="ascii" y modo="matplotlib".
        """
        rm, cm = self.estado_actual.pos_raton
        rg, cg = self.estado_actual.pos_gato
        w = self.estado_actual.mapa
        cd = self.estado_actual.cooldown_restante
        nombre_m = "A" if w == 0 else "B"

        if modo in ["ascii", "human", "ansi"]:
            lineas = []
            encabezado = (
                f"┌{'─' * (self.columnas * 4 - 1)}┐\n"
                f"│ Calles y Avenidas [{nombre_m}] | Cooldown: {cd} | Paso: {self.pasos_actuales:3d} │\n"
                f"├{'─' * (self.columnas * 4 - 1)}┤"
            )
            lineas.append(encabezado)

            for r in range(self.filas):
                # Línea de casillas y paredes verticales
                fila_str = "│"
                for c in range(self.columnas):
                    if (r, c) == (rm, cm) and (r, c) == (rg, cg):
                        celda = "💥 "
                    elif (r, c) == (rm, cm):
                        celda = "🐭 "
                    elif (r, c) == (rg, cg):
                        celda = "🐱 "
                    elif (r, c) == self.salida:
                        celda = "🧀 "
                    else:
                        celda = " · "

                    fila_str += celda
                    if c < self.columnas - 1:
                        hay_muro_v = self.hay_pared((r, c), (r, c + 1), w)
                        fila_str += "│" if hay_muro_v else " "
                fila_str += "│"
                lineas.append(fila_str)

                # Línea de paredes horizontales entre filas
                if r < self.filas - 1:
                    sep_str = "│"
                    for c in range(self.columnas):
                        hay_muro_h = self.hay_pared((r, c), (r + 1, c), w)
                        sep_str += "───" if hay_muro_h else "   "
                        if c < self.columnas - 1:
                            sep_str += "┼"
                    sep_str += "│"
                    lineas.append(sep_str)

            lineas.append(f"└{'─' * (self.columnas * 4 - 1)}┘")
            resultado_ascii = "\n".join(lineas)
            if modo == "human":
                print(resultado_ascii)
            return resultado_ascii

        elif modo == "matplotlib":
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.set_xlim(-0.5, self.columnas - 0.5)
            ax.set_ylim(self.filas - 0.5, -0.5)
            ax.set_aspect("equal")

            # Cuadrícula base
            for r in range(self.filas + 1):
                ax.axhline(r - 0.5, color="#e0e0e0", linestyle=":", linewidth=0.8)
            for c in range(self.columnas + 1):
                ax.axvline(c - 0.5, color="#e0e0e0", linestyle=":", linewidth=0.8)

            # Muros del mapa activo
            for (r1, c1), (r2, c2) in self.paredes[w]:
                if r1 == r2:  # Muro vertical entre c1 y c2
                    c_sep = max(c1, c2) - 0.5
                    ax.plot(
                        [c_sep, c_sep],
                        [r1 - 0.5, r1 + 0.5],
                        color="#2b2d42",
                        linewidth=3.5,
                        solid_capstyle="round",
                    )
                else:  # Muro horizontal entre r1 y r2
                    r_sep = max(r1, r2) - 0.5
                    ax.plot(
                        [c1 - 0.5, c1 + 0.5],
                        [r_sep, r_sep],
                        color="#2b2d42",
                        linewidth=3.5,
                        solid_capstyle="round",
                    )

            # Elementos del juego
            ax.scatter(
                self.salida[1],
                self.salida[0],
                marker="s",
                s=400,
                color="#52b788",
                label="Salida (Queso)",
                edgecolors="black",
                zorder=4,
            )
            ax.scatter(
                rg,
                cg,
                marker="o",
                s=350,
                color="#e63946",
                label="Gato",
                edgecolors="black",
                zorder=5,
            )
            ax.scatter(
                rm,
                cm,
                marker="^",
                s=300,
                color="#1d3557",
                label="Ratón",
                edgecolors="black",
                zorder=6,
            )

            ax.set_title(
                f"Calles y Avenidas - Mapa {nombre_m} | Cooldown: {cd} | Paso: {self.pasos_actuales}",
                fontsize=12,
                fontweight="bold",
            )
            ax.set_xticks(range(self.columnas))
            ax.set_yticks(range(self.filas))
            ax.legend(loc="upper right", framealpha=0.9)
            plt.tight_layout()

            if ruta_guardado:
                plt.savefig(ruta_guardado, dpi=150, bbox_inches="tight")
                plt.close(fig)
            else:
                plt.show()
            return None
        else:
            raise ValueError(f"Modo de render no reconocido: '{modo}'. Use 'ascii', 'human' o 'matplotlib'.")


# Aliases de compatibilidad canónica
EntornoCallesYAvenidas = CallesAvenidasEnv
EstadoJuego = Estado

__all__ = ["CallesAvenidasEnv", "Estado", "EntornoCallesYAvenidas", "EstadoJuego"]


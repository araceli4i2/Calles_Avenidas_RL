"""
Módulo del entorno 'Calles y Avenidas' para Aprendizaje por Refuerzo.
Implementa el entorno CallesAvenidasEnv con interfaz estándar Gymnasium:
reset(seed), step(accion) -> (estado, recompensa, terminado, truncado, info).

Todas las reglas, recompensas, dimensiones y parámetros se obtienen exclusivamente
de reglas.yaml a través del módulo config.py.
"""

from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np

from config import ReglasConfig, cargar_config


class Estado(tuple):
    """
    Representa el estado observable discreto del juego Calles y Avenidas:
    - pos_raton: (fila, col) de la posición del ratón.
    - pos_gato: (fila, col) de la posición del gato.
    - mapa: 0 para configuración 'A', 1 para configuración 'B'.
    - cooldown_restante: pasos restantes que debe esperar el ratón antes de volver a girar.
    - cargas_tunel (opcional): cargas disponibles de túnel (solo si la habilidad está activa).
    - cargas_sprint (opcional): cargas disponibles de sprint (solo si la habilidad está activa).

    Hereda de tuple para garantizar inmutabilidad, hashabilidad y compatibilidad hacia atrás.
    """

    def __new__(cls, *args, **kwargs):
        if kwargs:
            pos_raton = kwargs.get("pos_raton")
            pos_gato = kwargs.get("pos_gato")
            mapa = kwargs.get("mapa", 0)
            cooldown_restante = kwargs.get("cooldown_restante", 0)
            cargas_tunel = kwargs.get("cargas_tunel", None)
            cargas_sprint = kwargs.get("cargas_sprint", None)

            if pos_raton is not None:
                pos_raton = (int(pos_raton[0]), int(pos_raton[1]))
            if pos_gato is not None:
                pos_gato = (int(pos_gato[0]), int(pos_gato[1]))
            w = 0 if str(mapa).upper() == "A" else (1 if str(mapa).upper() == "B" else int(mapa))

            elems = [pos_raton, pos_gato, w, int(cooldown_restante)]
            if cargas_tunel is not None:
                elems.append(int(cargas_tunel))
                if cargas_sprint is not None:
                    elems.append(int(cargas_sprint))
            elif cargas_sprint is not None:
                elems.append(int(cargas_sprint))
            return super().__new__(cls, tuple(elems))

        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            args = tuple(args[0])

        if len(args) == 4:
            # (pos_raton, pos_gato, mapa, cd)
            pr = (int(args[0][0]), int(args[0][1]))
            pg = (int(args[1][0]), int(args[1][1]))
            w = 0 if str(args[2]).upper() == "A" else (1 if str(args[2]).upper() == "B" else int(args[2]))
            return super().__new__(cls, (pr, pg, w, int(args[3])))

        elif len(args) == 5:
            # (pos_raton, pos_gato, mapa, cd, cargas_tunel)
            pr = (int(args[0][0]), int(args[0][1]))
            pg = (int(args[1][0]), int(args[1][1]))
            w = 0 if str(args[2]).upper() == "A" else (1 if str(args[2]).upper() == "B" else int(args[2]))
            return super().__new__(cls, (pr, pg, w, int(args[3]), int(args[4])))

        elif len(args) == 6:
            # Si el primer elemento es tupla/lista -> (pos_raton, pos_gato, mapa, cd, c_tunel, c_sprint)
            if isinstance(args[0], (tuple, list)):
                pr = (int(args[0][0]), int(args[0][1]))
                pg = (int(args[1][0]), int(args[1][1]))
                w = 0 if str(args[2]).upper() == "A" else (1 if str(args[2]).upper() == "B" else int(args[2]))
                return super().__new__(cls, (pr, pg, w, int(args[3]), int(args[4]), int(args[5])))
            else:
                # 6 enteros planos para nivel 0: (rm, cm, rg, cg, w, cd)
                w = 0 if str(args[4]).upper() == "A" else (1 if str(args[4]).upper() == "B" else int(args[4]))
                return super().__new__(
                    cls,
                    ((int(args[0]), int(args[1])), (int(args[2]), int(args[3])), w, int(args[5])),
                )

        elif len(args) == 7:
            # 7 enteros planos para nivel 1: (rm, cm, rg, cg, w, cd, c_tun)
            w = 0 if str(args[4]).upper() == "A" else (1 if str(args[4]).upper() == "B" else int(args[4]))
            return super().__new__(
                cls,
                ((int(args[0]), int(args[1])), (int(args[2]), int(args[3])), w, int(args[5]), int(args[6])),
            )

        elif len(args) == 8:
            # 8 enteros planos para nivel 2: (rm, cm, rg, cg, w, cd, c_tun, c_spr)
            w = 0 if str(args[4]).upper() == "A" else (1 if str(args[4]).upper() == "B" else int(args[4]))
            return super().__new__(
                cls,
                (
                    (int(args[0]), int(args[1])),
                    (int(args[2]), int(args[3])),
                    w,
                    int(args[5]),
                    int(args[6]),
                    int(args[7]),
                ),
            )

        return super().__new__(cls, args)

    @property
    def pos_raton(self) -> Tuple[int, int]:
        return self[0]

    @property
    def pos_gato(self) -> Tuple[int, int]:
        return self[1]

    @property
    def mapa(self) -> int:
        return self[2]

    @property
    def cooldown_restante(self) -> int:
        return self[3]

    @property
    def cargas_tunel(self) -> int:
        return self[4] if len(self) > 4 else 0

    @property
    def cargas_sprint(self) -> int:
        return self[5] if len(self) > 5 else 0

    @property
    def raton_fila(self) -> int:
        return self[0][0]

    @property
    def raton_col(self) -> int:
        return self[0][1]

    @property
    def gato_fila(self) -> int:
        return self[1][0]

    @property
    def gato_col(self) -> int:
        return self[1][1]

    @property
    def config_paredes(self) -> int:
        return self[2]

    @property
    def cooldown_giro(self) -> int:
        return self[3]

    @property
    def nombre_mapa(self) -> str:
        return "A" if self[2] == 0 else "B"

    def como_tupla(self) -> Tuple:
        base = (
            self.raton_fila,
            self.raton_col,
            self.gato_fila,
            self.gato_col,
            self.mapa,
            self.cooldown_restante,
        )
        if len(self) == 5:
            return base + (self[4],)
        elif len(self) == 6:
            return base + (self[4], self[5])
        return base

    def _replace(self, **kwargs):
        pos_raton = kwargs.get("pos_raton", self.pos_raton)
        pos_gato = kwargs.get("pos_gato", self.pos_gato)
        mapa = kwargs.get("mapa", self.mapa)
        cooldown_restante = kwargs.get("cooldown_restante", self.cooldown_restante)
        if len(self) == 4:
            return Estado(pos_raton=pos_raton, pos_gato=pos_gato, mapa=mapa, cooldown_restante=cooldown_restante)
        elif len(self) == 5:
            cargas_tunel = kwargs.get("cargas_tunel", self.cargas_tunel)
            return Estado(pos_raton=pos_raton, pos_gato=pos_gato, mapa=mapa, cooldown_restante=cooldown_restante, cargas_tunel=cargas_tunel)
        elif len(self) == 6:
            cargas_tunel = kwargs.get("cargas_tunel", self.cargas_tunel)
            cargas_sprint = kwargs.get("cargas_sprint", self.cargas_sprint)
            return Estado(pos_raton=pos_raton, pos_gato=pos_gato, mapa=mapa, cooldown_restante=cooldown_restante, cargas_tunel=cargas_tunel, cargas_sprint=cargas_sprint)
        return self

    def __repr__(self) -> str:
        if len(self) == 4:
            return (
                f"Estado(pos_raton={self[0]}, pos_gato={self[1]}, mapa={self[2]}, "
                f"cooldown_restante={self[3]})"
            )
        elif len(self) == 5:
            return (
                f"Estado(pos_raton={self[0]}, pos_gato={self[1]}, mapa={self[2]}, "
                f"cooldown_restante={self[3]}, cargas_tunel={self[4]})"
            )
        elif len(self) == 6:
            return (
                f"Estado(pos_raton={self[0]}, pos_gato={self[1]}, mapa={self[2]}, "
                f"cooldown_restante={self[3]}, cargas_tunel={self[4]}, cargas_sprint={self[5]})"
            )
        return super().__repr__()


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

    # Acciones de habilidad Túnel (5..8)
    ACCION_TUNEL_ARRIBA: int = 5
    ACCION_TUNEL_ABAJO: int = 6
    ACCION_TUNEL_IZQUIERDA: int = 7
    ACCION_TUNEL_DERECHA: int = 8

    # Acciones de habilidad Sprint (9..12)
    ACCION_SPRINT_ARRIBA: int = 9
    ACCION_SPRINT_ABAJO: int = 10
    ACCION_SPRINT_IZQUIERDA: int = 11
    ACCION_SPRINT_DERECHA: int = 12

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

        # Habilidades activas según perfil/configuración
        self.tunel_activo: bool = bool(self.config.habilidades.tunel.activa)
        self.sprint_activo: bool = bool(self.config.habilidades.sprint.activa)
        self.cargas_max_tunel: int = int(self.config.habilidades.tunel.cargas)
        self.cargas_max_sprint: int = int(self.config.habilidades.sprint.cargas)

        # Configurar nombres de acciones según habilidades activas
        self.nombres_acciones: List[str] = ["arriba", "abajo", "izquierda", "derecha", "girar"]
        if self.tunel_activo:
            self.nombres_acciones.extend([
                "tunel_arriba",
                "tunel_abajo",
                "tunel_izquierda",
                "tunel_derecha",
            ])
        if self.sprint_activo:
            self.nombres_acciones.extend([
                "sprint_arriba",
                "sprint_abajo",
                "sprint_izquierda",
                "sprint_derecha",
            ])

        self.num_acciones: int = len(self.nombres_acciones)
        self.NOMBRES_ACCIONES = self.nombres_acciones  # Compatibilidad con accesos de instancia

        # Desplazamientos espaciales para las acciones de movimiento
        self.deltas_accion: Dict[int, Tuple[int, int]] = {
            self.ACCION_ARRIBA: (-1, 0),
            self.ACCION_ABAJO: (1, 0),
            self.ACCION_IZQUIERDA: (0, -1),
            self.ACCION_DERECHA: (0, 1),
        }
        self.deltas_tunel: Dict[int, Tuple[int, int]] = {
            self.ACCION_TUNEL_ARRIBA: (-1, 0),
            self.ACCION_TUNEL_ABAJO: (1, 0),
            self.ACCION_TUNEL_IZQUIERDA: (0, -1),
            self.ACCION_TUNEL_DERECHA: (0, 1),
        }
        self.deltas_sprint: Dict[int, Tuple[int, int]] = {
            self.ACCION_SPRINT_ARRIBA: (-1, 0),
            self.ACCION_SPRINT_ABAJO: (1, 0),
            self.ACCION_SPRINT_IZQUIERDA: (0, -1),
            self.ACCION_SPRINT_DERECHA: (0, 1),
        }

        self.cooldown_max: int = self.config.giro.cooldown

        # Total de estados discretos: N x N x N x N x 2 x (cooldown_max + 1) [* (cargas_tunel + 1)] [* (cargas_sprint + 1)]
        self.num_estados_base: int = (
            self.filas * self.columnas * self.filas * self.columnas * 2 * (self.cooldown_max + 1)
        )
        self.num_estados: int = self.num_estados_base
        if self.tunel_activo:
            self.num_estados *= (self.cargas_max_tunel + 1)
        if self.sprint_activo:
            self.num_estados *= (self.cargas_max_sprint + 1)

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

    def _crear_estado(
        self,
        pos_raton: Tuple[int, int],
        pos_gato: Tuple[int, int],
        mapa: int,
        cooldown_restante: int,
        cargas_tunel: Optional[int] = None,
        cargas_sprint: Optional[int] = None,
    ) -> Estado:
        """Crea una instancia de Estado con la longitud exacta requerida por el perfil activo."""
        if self.tunel_activo and self.sprint_activo:
            c_tun = self.cargas_max_tunel if cargas_tunel is None else int(cargas_tunel)
            c_spr = self.cargas_max_sprint if cargas_sprint is None else int(cargas_sprint)
            return Estado(pos_raton, pos_gato, mapa, cooldown_restante, c_tun, c_spr)
        elif self.tunel_activo:
            c_tun = self.cargas_max_tunel if cargas_tunel is None else int(cargas_tunel)
            return Estado(pos_raton, pos_gato, mapa, cooldown_restante, c_tun)
        elif self.sprint_activo:
            c_spr = self.cargas_max_sprint if cargas_sprint is None else int(cargas_sprint)
            return Estado(pos_raton, pos_gato, mapa, cooldown_restante, c_spr)
        else:
            return Estado(pos_raton, pos_gato, mapa, cooldown_restante)

    def _crear_estado_inicial(self) -> Estado:
        """Crea el estado inicial del episodio según reglas.yaml."""
        return self._crear_estado(
            pos_raton=self.inicio_raton,
            pos_gato=self.inicio_gato,
            mapa=0,  # Inicia en mapa A
            cooldown_restante=0,  # Disponible para girar inmediatamente
            cargas_tunel=self.cargas_max_tunel if self.tunel_activo else None,
            cargas_sprint=self.cargas_max_sprint if self.sprint_activo else None,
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
        Soporta Estado, tuplas estructuradas o tuplas de coordenadas planas.
        """
        if isinstance(estado, (int, np.integer)):
            if not (0 <= estado < self.num_estados):
                raise ValueError(f"Índice de estado {estado} fuera del rango [0, {self.num_estados - 1}].")
            return int(estado)

        c_tunel = self.cargas_max_tunel if self.tunel_activo else 0
        c_sprint = self.cargas_max_sprint if self.sprint_activo else 0

        if hasattr(estado, "pos_raton") and hasattr(estado, "pos_gato"):
            rm, cm = estado.pos_raton
            rg, cg = estado.pos_gato
            w = estado.mapa
            cd = estado.cooldown_restante
            if self.tunel_activo:
                c_tunel = estado.cargas_tunel
            if self.sprint_activo:
                c_sprint = estado.cargas_sprint
        elif isinstance(estado, (tuple, list)):
            if len(estado) == 4:
                pos_r, pos_g, w, cd = estado
                rm, cm = pos_r[0], pos_r[1]
                rg, cg = pos_g[0], pos_g[1]
            elif len(estado) == 5:
                pos_r, pos_g, w, cd, c_tunel = estado
                rm, cm = pos_r[0], pos_r[1]
                rg, cg = pos_g[0], pos_g[1]
            elif len(estado) == 6:
                if isinstance(estado[0], (tuple, list)):
                    pos_r, pos_g, w, cd, c_tunel, c_sprint = estado
                    rm, cm = pos_r[0], pos_r[1]
                    rg, cg = pos_g[0], pos_g[1]
                else:
                    rm, cm, rg, cg, w, cd = estado
            elif len(estado) == 7:
                rm, cm, rg, cg, w, cd, c_tunel = estado
            elif len(estado) == 8:
                rm, cm, rg, cg, w, cd, c_tunel, c_sprint = estado
            else:
                raise ValueError(f"Formato de estado no reconocido: {estado}")
        else:
            raise ValueError(f"Formato de estado no reconocido: {estado}")

        # Normalizar mapa (admite 'A' -> 0, 'B' -> 1)
        if isinstance(w, str):
            w = 0 if w.upper() == "A" else 1

        base_idx = int(
            ((((rm * self.columnas + cm) * self.filas + rg) * self.columnas + cg) * 2 + int(w))
            * (self.cooldown_max + 1)
            + int(cd)
        )

        if self.tunel_activo and self.sprint_activo:
            idx = (base_idx * (self.cargas_max_tunel + 1) + int(c_tunel)) * (self.cargas_max_sprint + 1) + int(c_sprint)
        elif self.tunel_activo:
            idx = base_idx * (self.cargas_max_tunel + 1) + int(c_tunel)
        elif self.sprint_activo:
            idx = base_idx * (self.cargas_max_sprint + 1) + int(c_sprint)
        else:
            idx = base_idx

        return int(idx)

    def decodificar_estado(self, indice: int) -> Estado:
        """
        Decodifica un índice entero en un objeto Estado según las habilidades activas.
        """
        if not (0 <= indice < self.num_estados):
            raise ValueError(f"Índice {indice} fuera de rango [0, {self.num_estados - 1}].")

        resto = indice
        c_sprint = None
        c_tunel = None

        if self.tunel_activo and self.sprint_activo:
            c_sprint = resto % (self.cargas_max_sprint + 1)
            resto = resto // (self.cargas_max_sprint + 1)
            c_tunel = resto % (self.cargas_max_tunel + 1)
            resto = resto // (self.cargas_max_tunel + 1)
        elif self.tunel_activo:
            c_tunel = resto % (self.cargas_max_tunel + 1)
            resto = resto // (self.cargas_max_tunel + 1)
        elif self.sprint_activo:
            c_sprint = resto % (self.cargas_max_sprint + 1)
            resto = resto // (self.cargas_max_sprint + 1)

        cd = resto % (self.cooldown_max + 1)
        resto = resto // (self.cooldown_max + 1)
        w = resto % 2
        resto = resto // 2
        cg = resto % self.columnas
        resto = resto // self.columnas
        rg = resto % self.filas
        resto = resto // self.filas
        cm = resto % self.columnas
        rm = resto // self.columnas

        return self._crear_estado(
            pos_raton=(rm, cm),
            pos_gato=(rg, cg),
            mapa=w,
            cooldown_restante=cd,
            cargas_tunel=c_tunel,
            cargas_sprint=c_sprint,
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
            "habilidad_usada": None,
            "cargas_tunel": self.estado_actual.cargas_tunel,
            "cargas_sprint": self.estado_actual.cargas_sprint,
        }
        return self.estado_actual, info

    def acciones_validas(self, estado: Optional[Union[Estado, Tuple, int]] = None) -> List[int]:
        """
        Retorna la lista de acciones válidas para el agente en el estado dado:
        - Movimientos (0, 1, 2, 3): válidos si no hay pared ni límite de tablero en esa dirección.
        - Giro (4): válido únicamente si cooldown_restante == 0.
        - Túnel (5, 6, 7, 8): válido si hay pared en esa dirección y no es borde, y cargas_tunel > 0.
        - Sprint (9, 10, 11, 12): válido si ambos tramos están libres y dentro del tablero, y cargas_sprint > 0.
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

        # 1. Movimientos direccionales ordinarios
        for a, (dr, dc) in self.deltas_accion.items():
            nr, nc = rm + dr, cm + dc
            if self.es_celda_valida(nr, nc) and not self.hay_pared((rm, cm), (nr, nc), mapa):
                acciones.append(a)

        # 2. Giro de paredes
        if est.cooldown_restante == 0:
            acciones.append(self.ACCION_GIRAR)

        # 3. Túnel (5..8)
        if self.tunel_activo and est.cargas_tunel > 0:
            for a, (dr, dc) in self.deltas_tunel.items():
                nr, nc = rm + dr, cm + dc
                if self.es_celda_valida(nr, nc) and self.hay_pared((rm, cm), (nr, nc), mapa):
                    acciones.append(a)

        # 4. Sprint (9..12)
        if self.sprint_activo and est.cargas_sprint > 0:
            for a, (dr, dc) in self.deltas_sprint.items():
                mid_r, mid_c = rm + dr, cm + dc
                end_r, end_c = rm + 2 * dr, cm + 2 * dc
                if self.es_celda_valida(mid_r, mid_c) and self.es_celda_valida(end_r, end_c):
                    if not self.hay_pared((rm, cm), (mid_r, mid_c), mapa) and not self.hay_pared(
                        (mid_r, mid_c), (end_r, end_c), mapa
                    ):
                        acciones.append(a)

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
        c_tun = est.cargas_tunel
        c_spr = est.cargas_sprint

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
        nuevo_c_tun = c_tun
        nuevo_c_spr = c_spr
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

        elif self.tunel_activo and accion in self.deltas_tunel:
            dr, dc = self.deltas_tunel[accion]
            dest_r, dest_c = rm + dr, cm + dc
            # Válido solo si no es borde, hay pared en esa dirección y tiene cargas
            if (c_tun > 0) and self.es_celda_valida(dest_r, dest_c) and self.hay_pared((rm, cm), (dest_r, dest_c), w):
                nuevo_rm, nuevo_cm = dest_r, dest_c
                nuevo_c_tun = c_tun - 1
                recompensa_paso = self.config.recompensas.habilidad
            else:
                # Acción inválida o sin carga: choque, no se consume carga
                recompensa_paso = self.config.recompensas.choque_pared
                nuevo_rm, nuevo_cm = rm, cm

        elif self.sprint_activo and accion in self.deltas_sprint:
            dr, dc = self.deltas_sprint[accion]
            mid_r, mid_c = rm + dr, cm + dc
            end_r, end_c = rm + 2 * dr, cm + 2 * dc
            # Válido solo si ambos tramos están dentro del tablero, libres de pared y tiene cargas
            es_valido = (
                (c_spr > 0)
                and self.es_celda_valida(mid_r, mid_c)
                and self.es_celda_valida(end_r, end_c)
                and not self.hay_pared((rm, cm), (mid_r, mid_c), w)
                and not self.hay_pared((mid_r, mid_c), (end_r, end_c), w)
            )
            if es_valido:
                nuevo_c_spr = c_spr - 1
                recompensa_paso = self.config.recompensas.habilidad

                pos_mid = (mid_r, mid_c)
                pos_end = (end_r, end_c)

                # Si pasa por la salida en el primer tramo -> Victoria inmediata
                if pos_mid == self.salida:
                    sig = self._crear_estado(pos_mid, pos_gato_inicial, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
                    return [(1.0, sig, self.config.recompensas.salida, True)]

                # Si pasa por la casilla del gato en el primer tramo -> Derrota inmediata
                if self.config.captura.misma_casilla and pos_mid == pos_gato_inicial:
                    sig = self._crear_estado(pos_mid, pos_gato_inicial, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
                    return [(1.0, sig, self.config.recompensas.captura, True)]

                nuevo_rm, nuevo_cm = end_r, end_c
            else:
                # Acción inválida o sin carga: choque, no se consume carga
                recompensa_paso = self.config.recompensas.choque_pared
                nuevo_rm, nuevo_cm = rm, cm

        else:
            raise ValueError(f"Acción inválida {accion}. Debe estar entre 0 y {self.num_acciones - 1}.")

        nueva_pos_raton = (nuevo_rm, nuevo_cm)

        # Chequeo 1: Ratón llega a la salida -> Victoria inmediata (el gato no mueve)
        if nueva_pos_raton == self.salida:
            sig = self._crear_estado(nueva_pos_raton, pos_gato_inicial, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
            return [(1.0, sig, self.config.recompensas.salida, True)]

        # Chequeo 2: Ratón camina hacia la casilla del gato -> Derrota inmediata
        if self.config.captura.misma_casilla and nueva_pos_raton == pos_gato_inicial:
            sig = self._crear_estado(nueva_pos_raton, pos_gato_inicial, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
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
                sig = self._crear_estado(nueva_pos_raton, nueva_pos_gato, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
                transiciones.append((prob_gato, sig, self.config.recompensas.captura, True))
            else:
                sig = self._crear_estado(nueva_pos_raton, nueva_pos_gato, nuevo_w, nuevo_cd, nuevo_c_tun, nuevo_c_spr)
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
        tunel_usado = (
            self.tunel_activo
            and accion in self.deltas_tunel
            and siguiente_estado.cargas_tunel < self.estado_actual.cargas_tunel
        )
        sprint_usado = (
            self.sprint_activo
            and accion in self.deltas_sprint
            and siguiente_estado.cargas_sprint < self.estado_actual.cargas_sprint
        )
        habilidad_usada = "tunel" if tunel_usado else ("sprint" if sprint_usado else None)

        if accion == self.ACCION_GIRAR:
            choque = self.estado_actual.cooldown_restante > 0
        elif accion in self.deltas_accion:
            choque = (
                siguiente_estado.pos_raton == self.estado_actual.pos_raton
                and siguiente_estado.pos_raton != self.salida
            )
        elif self.tunel_activo and accion in self.deltas_tunel:
            choque = not tunel_usado
        elif self.sprint_activo and accion in self.deltas_sprint:
            choque = not sprint_usado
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
            "habilidad_usada": habilidad_usada,
            "cargas_tunel": siguiente_estado.cargas_tunel,
            "cargas_sprint": siguiente_estado.cargas_sprint,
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
            info_hab = ""
            if self.tunel_activo:
                info_hab += f" | T: {self.estado_actual.cargas_tunel}"
            if self.sprint_activo:
                info_hab += f" | S: {self.estado_actual.cargas_sprint}"

            encabezado = (
                f"┌{'─' * (self.columnas * 4 - 1)}┐\n"
                f"│ Calles y Avenidas [{nombre_m}] | Cooldown: {cd}{info_hab} | Paso: {self.pasos_actuales:3d} │\n"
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

            info_hab_plot = ""
            if self.tunel_activo:
                info_hab_plot += f" | T: {self.estado_actual.cargas_tunel}"
            if self.sprint_activo:
                info_hab_plot += f" | S: {self.estado_actual.cargas_sprint}"

            ax.set_title(
                f"Calles y Avenidas - Mapa {nombre_m} | Cooldown: {cd}{info_hab_plot} | Paso: {self.pasos_actuales}",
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

"""
Clase base abstracta para los agentes de Aprendizaje por Refuerzo
en el juego Calles y Avenidas (Fase 4).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class Agente(ABC):
    """
    Clase base estándar para todos los agentes de RL del proyecto.
    Lee automáticamente todos los hiperparámetros desde reglas.yaml
    y maneja la política de acciones válidas y el decaimiento de épsilon.
    """

    def __init__(self, entorno: Any, nombre: str = "Agente"):
        self.entorno = entorno
        self.nombre = nombre
        self.config = entorno.config
        self.num_estados = int(entorno.num_estados)
        self.num_acciones = int(entorno.num_acciones)
        # Importación tardía para evitar dependencia circular
        from metricas.seguimiento import SeguimientoMetricas
        self.metricas = SeguimientoMetricas(self.nombre)

        # ----------------------------------------------------
        # Lectura de Hiperparámetros de reglas.yaml (Regla 1)
        # ----------------------------------------------------
        hp = getattr(self.config, "hiperparametros", None)
        self.alpha = float(getattr(hp, "alpha", 0.1))
        self.gamma = float(getattr(hp, "gamma", 0.95))
        self.epsilon_inicio = float(getattr(hp, "epsilon_inicio", 1.0))
        self.epsilon_min = float(getattr(hp, "epsilon_min", 0.05))
        self.epsilon_decay = str(getattr(hp, "epsilon_decay", "por_episodio_exponencial"))
        self.epsilon = float(self.epsilon_inicio)

        # Semilla reproducible
        semilla = 42
        if hasattr(self.config, "experimento") and getattr(self.config.experimento, "semillas", None):
            semilla = int(self.config.experimento.semillas[0])
        self.rng = np.random.default_rng(semilla)

    def fijar_semilla(self, semilla: int) -> None:
        """Establece la semilla para reproducibilidad estricta."""
        self.rng = np.random.default_rng(semilla)

    def codificar_estado(self, estado: Any) -> int:
        """Codifica cualquier representación de estado a su índice entero."""
        codificar = getattr(
            self.entorno,
            "codificar_estado",
            getattr(self.entorno, "estado_a_indice", None),
        )
        return int(codificar(estado))

    def obtener_acciones_validas(self, estado: Any) -> List[int]:
        """Obtiene las acciones legalmente ejecutables en el estado actual."""
        if hasattr(self.entorno, "acciones_validas"):
            return self.entorno.acciones_validas(estado)
        return list(range(self.num_acciones))

    def actualizar_epsilon(self, episodio: int, total_episodios: int) -> float:
        """
        Decae épsilon según la política definida en reglas.yaml:
        - por_episodio_exponencial: decaimiento geométrico hasta epsilon_min.
        - lineal: reducción lineal paso a paso.
        """
        if total_episodios <= 1:
            self.epsilon = self.epsilon_min
            return self.epsilon

        if self.epsilon_decay == "por_episodio_exponencial":
            # Tasa calculada para alcanzar exactamente epsilon_min en el episodio final
            tasa = (self.epsilon_min / self.epsilon_inicio) ** (1.0 / float(total_episodios))
            self.epsilon = max(self.epsilon_min, self.epsilon_inicio * (tasa ** float(episodio)))
        elif self.epsilon_decay in ("exponencial_40pct", "calendario_b", "40pct", "exponencial_40_pct"):
            # Calendario B: epsilon_min alcanzado al 40 % del entrenamiento y constante después
            ep_limite = 0.4 * float(total_episodios)
            if float(episodio) >= ep_limite:
                self.epsilon = self.epsilon_min
            else:
                tasa = (self.epsilon_min / self.epsilon_inicio) ** (1.0 / ep_limite)
                self.epsilon = max(self.epsilon_min, self.epsilon_inicio * (tasa ** float(episodio)))
        elif self.epsilon_decay == "lineal":
            progreso = min(1.0, float(episodio) / float(total_episodios))
            self.epsilon = self.epsilon_inicio - progreso * (self.epsilon_inicio - self.epsilon_min)
        else:
            # Por defecto decaimiento suave
            self.epsilon = max(self.epsilon_min, self.epsilon * 0.9995)

        return self.epsilon

    def seleccionar_accion_eps_greedy(
        self,
        estado: Any,
        tabla_q: np.ndarray,
        entrenamiento: bool = True,
    ) -> int:
        """
        Selecciona una acción siguiendo la política epsilon-greedy
        restringida exclusivamente al subconjunto de acciones válidas.
        """
        s_idx = self.codificar_estado(estado)
        acciones_validas = self.obtener_acciones_validas(estado)

        if not acciones_validas:
            return 0

        # Exploración: selección uniforme entre acciones válidas
        if entrenamiento and self.rng.random() < self.epsilon:
            return int(self.rng.choice(acciones_validas))

        # Explotación: argmax sobre acciones válidas
        valores_validos = tabla_q[s_idx, acciones_validas]
        max_q = np.max(valores_validos)
        candidatos = [acciones_validas[i] for i in np.flatnonzero(valores_validos == max_q)]
        if not entrenamiento:
            return int(candidatos[0])
        return int(self.rng.choice(candidatos))

    @abstractmethod
    def seleccionar_accion(self, estado: Any, entrenamiento: bool = True) -> int:
        """Selecciona una acción dado el estado actual."""
        pass

    def guardar(self, ruta: Union[str, Path]) -> None:
        """Persiste los parámetros del agente (tablas V o Q)."""
        pass

    def cargar(self, ruta: Union[str, Path]) -> None:
        """Carga los parámetros persistidos del agente."""
        pass


# Alias de retrocompatibilidad
AgenteBase = Agente

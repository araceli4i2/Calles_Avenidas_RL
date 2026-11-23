"""
Paquete de métricas y evaluación para el proyecto Calles y Avenidas.
"""

from .seguimiento import SeguimientoMetricas, RegistroEpisodio
from .evaluador import EvaluadorPolitica
from .animaciones import (
    encontrar_semillas_representativas,
    asegurar_replay,
    generar_gif_partida,
    generar_gif_evolucion_lado_a_lado,
    generar_gif_comparativo,
    generar_todas_las_animaciones,
)

__all__ = [
    "SeguimientoMetricas",
    "RegistroEpisodio",
    "EvaluadorPolitica",
    "encontrar_semillas_representativas",
    "asegurar_replay",
    "generar_gif_partida",
    "generar_gif_evolucion_lado_a_lado",
    "generar_gif_comparativo",
    "generar_todas_las_animaciones",
]

"""
Paquete de generación y validación topológica de mapas para Calles y Avenidas.
"""

from .generador import (
    CandidatoMapa,
    camino_bfs,
    camino_conjunto_con_giros,
    verificar_grafo_completamente_conexo,
    generar_candidatos_mapas,
    dibujar_mapas_candidato,
    actualizar_reglas_yaml,
)

__all__ = [
    "CandidatoMapa",
    "camino_bfs",
    "camino_conjunto_con_giros",
    "verificar_grafo_completamente_conexo",
    "generar_candidatos_mapas",
    "dibujar_mapas_candidato",
    "actualizar_reglas_yaml",
]

"""
Script de exploración fina de palancas para encontrar la calibración óptima:
Objetivo:
- Aleatoria: entre 1.0% y 15.0%
- Política manual (BFS con giro): entre 40.0% y 80.0%
"""

from collections import deque
import copy
import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from probar_palancas import precalcular_distancias_salida, simular_metricas

base_cfg = cargar_config("reglas.yaml")

experimentos = [
    # (nombre, cambios_dict)
    ("Base (actual)", {}),
    ("mueve_cada=2", {"gato.mueve_cada": 2}),
    ("prob_rand=0.35", {"gato.prob_movimiento_aleatorio": 0.35}),
    ("prob_rand=0.50", {"gato.prob_movimiento_aleatorio": 0.50}),
    ("prob_rand=0.60", {"gato.prob_movimiento_aleatorio": 0.60}),
    ("prob_rand=0.70", {"gato.prob_movimiento_aleatorio": 0.70}),
    ("inicio_gato=[0,6]", {"tablero.inicio_gato": (0, 6)}),
    ("cruce=false", {"captura.cruce_de_posiciones": False}),
    ("mueve=2 + rand=0.50", {"gato.mueve_cada": 2, "gato.prob_movimiento_aleatorio": 0.50}),
    ("mueve=2 + cruce=false", {"gato.mueve_cada": 2, "captura.cruce_de_posiciones": False}),
    ("mueve=2 + inicio=[0,6]", {"gato.mueve_cada": 2, "tablero.inicio_gato": (0, 6)}),
    ("mueve=2 + inicio=[0,6] + rand=0.35", {"gato.mueve_cada": 2, "tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.35}),
    ("mueve=2 + inicio=[0,6] + rand=0.50", {"gato.mueve_cada": 2, "tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.50}),
    ("mueve=2 + cruce=false + rand=0.50", {"gato.mueve_cada": 2, "captura.cruce_de_posiciones": False, "gato.prob_movimiento_aleatorio": 0.50}),
    ("inicio=[0,6] + rand=0.60", {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.60}),
    ("inicio=[0,6] + rand=0.50 + cruce=false", {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.50, "captura.cruce_de_posiciones": False}),
    ("mueve=2 + limite=150", {"gato.mueve_cada": 2, "limite_pasos": 150}),
    ("mueve=2 + rand=0.50 + limite=150", {"gato.mueve_cada": 2, "gato.prob_movimiento_aleatorio": 0.50, "limite_pasos": 150}),
    ("mueve=2 + cruce=false + limite=150", {"gato.mueve_cada": 2, "captura.cruce_de_posiciones": False, "limite_pasos": 150}),
    ("mueve=2 + inicio=[0,6] + limite=150", {"gato.mueve_cada": 2, "tablero.inicio_gato": (0, 6), "limite_pasos": 150}),
    ("mueve=2 + cruce=false + rand=0.35", {"gato.mueve_cada": 2, "captura.cruce_de_posiciones": False, "gato.prob_movimiento_aleatorio": 0.35}),
]

print(f"{'Configuración':<40} | {'Aleatoria':<10} | {'BFS Sin Giro':<14} | {'BFS Con Giro':<14} | {'Cumple Objetivo'}")
print("=" * 95)

for nombre, cambios in experimentos:
    cfg = copy.deepcopy(base_cfg)
    for k, v in cambios.items():
        if k == "gato.mueve_cada":
            cfg.gato.mueve_cada = v
        elif k == "gato.prob_movimiento_aleatorio":
            cfg.gato.prob_movimiento_aleatorio = v
        elif k == "tablero.inicio_gato":
            cfg.tablero.inicio_gato = v
        elif k == "captura.cruce_de_posiciones":
            cfg.captura.cruce_de_posiciones = v
        elif k == "limite_pasos":
            cfg.limite_pasos = v

    env = CallesAvenidasEnv(config=cfg)
    res_aleat = simular_metricas(env, "aleatoria", num_partidas=1000, semilla=42)
    res_sin = simular_metricas(env, "bfs_sin_giro", num_partidas=1000, semilla=42)
    res_con = simular_metricas(env, "bfs_con_giro", num_partidas=1000, semilla=42)

    p_aleat = res_aleat["salida_pct"]
    p_sin = res_sin["salida_pct"]
    p_con = res_con["salida_pct"]

    cumple = (1.0 <= p_aleat <= 15.0) and (40.0 <= p_con <= 80.0)
    tag = "✅ SÍ" if cumple else "❌ No"

    print(f"{nombre:<40} | {p_aleat:>8.2f}% | {p_sin:>12.2f}% | {p_con:>12.2f}% | {tag}")

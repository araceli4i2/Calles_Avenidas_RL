"""
Script rápido para encontrar la configuración exacta que cumple:
- Aleatoria: entre 1.0% y 15.0%
- Manual (BFS con giro): entre 40.0% y 80.0%
"""

import copy
import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from probar_palancas import simular_metricas

base_cfg = cargar_config("reglas.yaml")

candidatos = [
    # Probar combinaciones de inicio_gato, prob_movimiento_aleatorio, cruce y mueve_cada
    {"nombre": "Base", "cfg": {}},
    {"nombre": "inicio=[0,6], p_rand=0.55", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.55}},
    {"nombre": "inicio=[0,6], p_rand=0.58", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.58}},
    {"nombre": "inicio=[0,6], p_rand=0.60", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.60}},
    {"nombre": "inicio=[0,6], p_rand=0.65", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.65}},
    {"nombre": "inicio=[1,6], p_rand=0.50", "cfg": {"tablero.inicio_gato": (1, 6), "gato.prob_movimiento_aleatorio": 0.50}},
    {"nombre": "inicio=[1,5], p_rand=0.50", "cfg": {"tablero.inicio_gato": (1, 5), "gato.prob_movimiento_aleatorio": 0.50}},
    {"nombre": "inicio=[6,0], p_rand=0.55", "cfg": {"gato.prob_movimiento_aleatorio": 0.55}},
    {"nombre": "inicio=[6,0], p_rand=0.60", "cfg": {"gato.prob_movimiento_aleatorio": 0.60}},
    {"nombre": "inicio=[0,6], mueve=2, p_rand=0.20", "cfg": {"tablero.inicio_gato": (0, 6), "gato.mueve_cada": 2, "gato.prob_movimiento_aleatorio": 0.20}},
    {"nombre": "inicio=[0,6], p_rand=0.50, limite=120", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.50, "limite_pasos": 120}},
    {"nombre": "inicio=[0,6], p_rand=0.55, limite=120", "cfg": {"tablero.inicio_gato": (0, 6), "gato.prob_movimiento_aleatorio": 0.55, "limite_pasos": 120}},
]

print(f"{'Configuración':<38} | {'Aleatoria':<10} | {'BFS Con Giro':<14} | {'Cumple Objetivo'}")
print("=" * 75)

for c in candidatos:
    cfg = copy.deepcopy(base_cfg)
    for k, v in c["cfg"].items():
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
    res_a = simular_metricas(env, "aleatoria", num_partidas=1000, semilla=42)
    res_c = simular_metricas(env, "bfs_con_giro", num_partidas=1000, semilla=42)

    pa = res_a["salida_pct"]
    pc = res_c["salida_pct"]
    cumple = (1.0 <= pa <= 15.0) and (40.0 <= pc <= 80.0)
    tag = "✅ SÍ" if cumple else "❌ No"

    print(f"{c['nombre']:<38} | {pa:>8.2f}% | {pc:>12.2f}% | {tag}")

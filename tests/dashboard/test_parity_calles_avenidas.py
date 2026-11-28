"""
Test de Paridad Exhaustiva: Comparación entre la lógica matemática de dashboard/datos.py
y la implementación canónica de CallesAvenidasEnv en la totalidad de los estados del entorno.
"""

import sys
import time
from pathlib import Path
import pytest

directorio_raiz = Path(__file__).resolve().parent.parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from entornos.calles_avenidas import CallesAvenidasEnv
from dashboard.datos import codificar_estado_matematico, cargar_paredes_reglas


def test_paridad_muros_mapas():
    """Verifica que los muros cargados desde reglas.yaml coinciden exactamente con CallesAvenidasEnv."""
    env = CallesAvenidasEnv(perfil="nivel0")
    muros_dashboard = cargar_paredes_reglas()

    # Muros Mapa A (0)
    muros_env_a = set(env.paredes[0])
    muros_dash_a = set(muros_dashboard[0])
    assert muros_dash_a == muros_env_a, f"Discrepancia en muros Mapa A: diff={muros_dash_a ^ muros_env_a}"
    assert len(muros_dash_a) == 35, f"Esperados 35 muros en Mapa A, encontrados {len(muros_dash_a)}"

    # Muros Mapa B (1)
    muros_env_b = set(env.paredes[1])
    muros_dash_b = set(muros_dashboard[1])
    assert muros_dash_b == muros_env_b, f"Discrepancia en muros Mapa B: diff={muros_dash_b ^ muros_env_b}"
    assert len(muros_dash_b) == 35, f"Esperados 35 muros en Mapa B, encontrados {len(muros_dash_b)}"


def test_paridad_exhaustiva_todos_los_estados_nivel0():
    """
    Verifica los 24.010 estados posibles de Nivel 0:
    Compara codificar_estado_matematico contra CallesAvenidasEnv.codificar_estado.
    """
    env = CallesAvenidasEnv(perfil="nivel0")
    num_estados = env.num_estados
    assert num_estados == 24010

    discrepancias = 0
    t0 = time.time()
    for s_idx in range(num_estados):
        est = env.decodificar_estado(s_idx)
        rm, cm = est.pos_raton
        rg, cg = est.pos_gato
        w = est.mapa
        cd = est.cooldown_restante

        # Codificación pura de dashboard/datos.py
        s_dash = codificar_estado_matematico(rm, cm, rg, cg, w, cd, c_tunel=0, nivel="nivel0")

        if s_dash != s_idx:
            discrepancias += 1
            if discrepancias <= 5:
                print(f"Discrepancia en Nivel 0 para estado {s_idx}: dash={s_dash} != env={s_idx} (est={est})")

    dur = time.time() - t0
    assert discrepancias == 0, f"Se encontraron {discrepancias} discrepancias en 24.010 estados de Nivel 0."
    print(f"\n[OK] Paridad 100% verificada en 24.010/24.010 estados de Nivel 0 ({dur:.3f} s).")


def test_paridad_exhaustiva_todos_los_estados_nivel1():
    """
    Verifica los 48.020 estados posibles de Nivel 1:
    Compara codificar_estado_matematico contra CallesAvenidasEnv.codificar_estado con túnel activo.
    """
    env = CallesAvenidasEnv(perfil="nivel1")
    num_estados = env.num_estados
    assert num_estados == 48020

    discrepancias = 0
    t0 = time.time()
    for s_idx in range(num_estados):
        est = env.decodificar_estado(s_idx)
        rm, cm = est.pos_raton
        rg, cg = est.pos_gato
        w = est.mapa
        cd = est.cooldown_restante
        c_tunel = est.cargas_tunel

        # Codificación pura de dashboard/datos.py
        s_dash = codificar_estado_matematico(rm, cm, rg, cg, w, cd, c_tunel=c_tunel, nivel="nivel1")

        if s_dash != s_idx:
            discrepancias += 1
            if discrepancias <= 5:
                print(f"Discrepancia en Nivel 1 para estado {s_idx}: dash={s_dash} != env={s_idx} (est={est})")

    dur = time.time() - t0
    assert discrepancias == 0, f"Se encontraron {discrepancias} discrepancias en 48.020 estados de Nivel 1."
    print(f"\n[OK] Paridad 100% verificada en 48.020/48.020 estados de Nivel 1 ({dur:.3f} s).")


if __name__ == "__main__":
    test_paridad_muros_mapas()
    test_paridad_exhaustiva_todos_los_estados_nivel0()
    test_paridad_exhaustiva_todos_los_estados_nivel1()
    print("\nTODOS LOS TESTS DE PARIDAD PASARON SATISFACTORIAMENTE.")

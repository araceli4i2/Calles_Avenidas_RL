"""
Pruebas unitarias para el entorno de simulación Calles y Avenidas.
Valida dinámicas del tablero, cooldown de giro, captura y transiciones estocásticas.
"""

import pytest
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv as EntornoCallesYAvenidas, Estado as EstadoJuego


@pytest.fixture
def entorno():
    cfg = cargar_config("reglas.yaml")
    return EntornoCallesYAvenidas(cfg)


def test_estado_inicial_y_reset(entorno):
    estado, info = entorno.reset(seed=42)
    assert estado.raton_fila == 0
    assert estado.raton_col == 0
    assert (estado.gato_fila, estado.gato_col) == entorno.config.tablero.inicio_gato
    assert estado.config_paredes == 0  # 'A'
    assert estado.cooldown_giro == 0
    assert info["pasos"] == 0
    assert not info["victoria"]
    assert not info["derrota"]
    assert len(info["hash_config"]) == 64


def test_biyeccion_indices_estados(entorno):
    estados_muestra = [
        EstadoJuego(0, 0, 6, 0, 0, 0),
        EstadoJuego(6, 6, 3, 2, 1, 3),
        EstadoJuego(3, 4, 1, 5, 0, 1),
        EstadoJuego(5, 6, 0, 1, 1, 4),
    ]
    for est in estados_muestra:
        idx = entorno.estado_a_indice(est)
        assert 0 <= idx < entorno.num_estados
        est_recuperado = entorno.indice_a_estado(idx)
        assert est == est_recuperado


def test_accion_girar_paredes_y_cooldown(entorno):
    entorno.reset(seed=10)
    estado_orig = entorno.estado_actual
    assert estado_orig.config_paredes == 0
    assert estado_orig.cooldown_giro == 0

    # 1. Girar paredes cuando cooldown == 0
    siguiente_estado, recompensa, terminado, truncado, info = entorno.step(
        entorno.ACCION_GIRAR
    )
    assert siguiente_estado.config_paredes == 1
    assert siguiente_estado.cooldown_giro == entorno.cooldown_max
    assert recompensa == entorno.config.giro.costo
    assert not terminado

    # 2. Intentar girar nuevamente inmediatamente (cooldown activo) -> penalización
    siguiente_2, recompensa_2, _, _, _ = entorno.step(entorno.ACCION_GIRAR)
    assert siguiente_2.config_paredes == 1  # No cambia de configuración
    assert recompensa_2 == entorno.config.recompensas.choque_pared


def test_choque_con_limite_tablero(entorno):
    entorno.reset(seed=10)
    # Ratón en (0, 0) e intenta ir ARRIBA (-1, 0) -> Choque
    siguiente_estado, recompensa, terminado, truncado, info = entorno.step(
        entorno.ACCION_ARRIBA
    )
    assert siguiente_estado.raton_fila == 0
    assert siguiente_estado.raton_col == 0
    assert recompensa == entorno.config.recompensas.choque_pared


def test_distribucion_transiciones_suma_uno(entorno):
    estados_test = [
        EstadoJuego(0, 0, 6, 0, 0, 0),
        EstadoJuego(2, 2, 4, 4, 1, 2),
        EstadoJuego(1, 1, 1, 2, 0, 0),
    ]
    for est in estados_test:
        for acc in range(entorno.num_acciones):
            dist = entorno.obtener_distribucion_transicion(est, acc)
            suma_probs = sum(p for p, _, _, _ in dist)
            assert abs(suma_probs - 1.0) < 1e-6


def test_llegada_a_la_salida(entorno):
    # Colocar ratón en (6, 5), con salida en (6, 6) y gato lejos en (0, 0)
    entorno.estado_actual = EstadoJuego(6, 5, 0, 0, 0, 0)

    siguiente, recompensa, terminado, truncado, info = entorno.step(
        entorno.ACCION_DERECHA
    )
    assert (siguiente.raton_fila, siguiente.raton_col) == (6, 6)
    assert terminado
    assert info["victoria"]
    assert recompensa == entorno.config.recompensas.salida

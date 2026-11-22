"""
Pruebas unitarias para el agente de Programación Dinámica (Iteración de Valor).
"""

import pytest
import numpy as np
from entornos.config_loader import cargar_configuracion
from entornos.calles_avenidas import CallesAvenidasEnv as EntornoCallesYAvenidas, Estado as EstadoJuego
from entornos.calles_avenidas import CallesAvenidasEnv
from config import cargar_config
from agentes.dp import (
    AgenteIteracionValor,
    iteracion_valor,
    evaluacion_politica,
    construir_matrices_transicion_sparse,
    guardar_referencia_dp,
)


@pytest.fixture
def agente_dp():
    config = cargar_configuracion("reglas.yaml", perfil="prototipo_5x5")
    entorno = EntornoCallesYAvenidas(config)
    agente = AgenteIteracionValor(entorno, theta=0.01, max_iteraciones=60)
    return agente


def test_precalcular_modelo_transiciones(agente_dp):
    agente_dp.precalcular_modelo_transiciones()
    assert agente_dp.modelo_transiciones is not None
    assert len(agente_dp.modelo_transiciones) == agente_dp.num_estados
    # Comprobar estado 0 y accion 0
    trans_0_0 = agente_dp.modelo_transiciones[0][0]
    assert len(trans_0_0) > 0
    suma_probs = sum(t[0] for t in trans_0_0)
    assert abs(suma_probs - 1.0) < 1e-6


def test_entrenamiento_iteracion_valor_convergencia(agente_dp):
    res = agente_dp.entrenar()
    assert "iteraciones_totales" in res
    assert res["iteraciones_totales"] > 0
    assert len(agente_dp.historial_deltas) == res["iteraciones_totales"]
    # Comprobar que los deltas decrecen en las últimas iteraciones
    if len(agente_dp.historial_deltas) > 5:
        assert agente_dp.historial_deltas[-1] <= agente_dp.historial_deltas[1]


def test_valores_queso_vs_gato(agente_dp):
    agente_dp.entrenar()
    pos_salida = agente_dp.config.tablero.salida

    # Estado donde el ratón está al lado de la salida y el gato lejos
    estado_cerca_salida = EstadoJuego(pos_salida[0], pos_salida[1] - 1, 0, 0, 0, 0)
    val_salida = agente_dp.obtener_valor_estado(estado_cerca_salida)

    # Estado donde el ratón está al lado del gato
    estado_cerca_gato = EstadoJuego(2, 2, 2, 3, 0, 0)
    val_gato = agente_dp.obtener_valor_estado(estado_cerca_gato)

    # El valor cerca de la salida debe ser mayor que el valor cerca del gato
    assert val_salida > val_gato


def test_guardar_y_cargar_dp(agente_dp, tmp_path):
    agente_dp.entrenar()
    ruta_guardado = str(tmp_path / "modelo_dp.npz")
    agente_dp.guardar(ruta_guardado)

    otro_agente = AgenteIteracionValor(agente_dp.entorno)
    otro_agente.cargar(ruta_guardado)

    np.testing.assert_allclose(agente_dp.V, otro_agente.V)
    np.testing.assert_allclose(agente_dp.Q, otro_agente.Q)
    np.testing.assert_array_equal(agente_dp.politica, otro_agente.politica)


def test_iteracion_valor_funcional_5x5():
    """Prueba la API funcional de iteracion_valor en el entorno CallesAvenidasEnv 5x5."""
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    V, Q, politica, deltas = iteracion_valor(env, gamma=0.95, tol=1e-5, max_iteraciones=100)

    assert V.shape == (env.num_estados,)
    assert Q.shape == (env.num_estados, 5)
    assert politica.shape == (env.num_estados,)
    assert len(deltas) > 0
    assert deltas[-1] < 1e-5

    # Para todos los estados, el valor V*(s) debe ser el máximo sobre acciones en Q*(s, a)
    max_Q = np.max(Q, axis=1)
    np.testing.assert_allclose(V, max_Q, atol=1e-6)

    # La política debe corresponder al argmax de Q
    mejor_accion = np.argmax(Q, axis=1)
    np.testing.assert_array_equal(politica, mejor_accion)


def test_evaluacion_politica_exacta_5x5():
    """Prueba que evaluacion_politica sobre la política óptima pi* reproduce V*."""
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    V_opt, Q_opt, pol_opt, _ = iteracion_valor(env, gamma=0.95, tol=1e-6)
    V_eval = evaluacion_politica(env, pol_opt, gamma=0.95)

    # El V evaluado analíticamente debe ser virtualmente idéntico a V*
    np.testing.assert_allclose(V_opt, V_eval, atol=1e-4)


def test_estados_terminales_en_matrices_transicion():
    """Verifica que los estados terminales no tengan transiciones salientes activas."""
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    matrices_sparse, _, _ = construir_matrices_transicion_sparse(env)

    # Verificar para cada acción que un estado terminal tenga fila vacía (sin transiciones futuras)
    # Por ejemplo, si el ratón está en la salida
    s_salida = env.codificar_estado((env.salida, (0, 4), 0, 0))
    for a in range(env.num_acciones):
        fila = matrices_sparse[a].getrow(s_salida)
        assert fila.nnz == 0, f"El estado terminal {s_salida} no debe transicionar a ningún estado posterior."


def test_guardar_referencia_dp(tmp_path):
    """Verifica el guardado y consistencia de los artefactos de referencia en disco."""
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    V, Q, pol, deltas = iteracion_valor(env, gamma=0.95, tol=1e-4)
    res_dir = guardar_referencia_dp(
        env=env,
        V_opt=V,
        Q_opt=Q,
        politica_opt=pol,
        historial_deltas=deltas,
        tiempo_segundos=0.1,
        metricas_sim={"tasa_salida": 1.0},
        ruta_base=str(tmp_path),
    )

    assert (res_dir / "valores_v.npy").exists()
    assert (res_dir / "valores_q.npy").exists()
    assert (res_dir / "politica.npy").exists()
    assert (res_dir / "modelo_dp.npz").exists()
    assert (res_dir / "metadata.json").exists()

"""
Pruebas unitarias para los agentes Monte Carlo, TD(0), Q-Learning y SARSA.
"""

import pytest
import numpy as np
from entornos.config_loader import cargar_configuracion
from entornos.calles_avenidas import CallesAvenidasEnv as EntornoCallesYAvenidas
from agentes.montecarlo import AgenteMonteCarlo
from agentes.td0 import AgenteTD0
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA


@pytest.fixture
def entorno():
    config = cargar_configuracion("reglas.yaml")
    return EntornoCallesYAvenidas(config)


def test_agente_monte_carlo_entrenamiento_y_persistencia(entorno, tmp_path):
    agente = AgenteMonteCarlo(entorno)
    metricas = agente.entrenar(num_episodios=15)
    assert len(metricas.historial) == 15
    assert agente.epsilon < 1.0

    # Comprobar acción válida
    estado, _ = entorno.reset()
    accion = agente.seleccionar_accion(estado, entrenamiento=False)
    assert 0 <= accion < entorno.num_acciones

    # Persistencia
    ruta = str(tmp_path / "mc.npz")
    agente.guardar(ruta)
    otro = AgenteMonteCarlo(entorno)
    otro.cargar(ruta)
    np.testing.assert_allclose(agente.Q, otro.Q)


def test_agente_td0_entrenamiento_y_persistencia(entorno, tmp_path):
    agente = AgenteTD0(entorno)
    metricas = agente.entrenar(num_episodios=15)
    assert len(metricas.historial) == 15
    assert agente.epsilon < 1.0

    estado, _ = entorno.reset()
    accion = agente.seleccionar_accion(estado, entrenamiento=False)
    assert 0 <= accion < entorno.num_acciones

    ruta = str(tmp_path / "td0.npz")
    agente.guardar(ruta)
    otro = AgenteTD0(entorno)
    otro.cargar(ruta)
    np.testing.assert_allclose(agente.V, otro.V)
    np.testing.assert_allclose(agente.Q, otro.Q)


def test_agente_q_learning_entrenamiento_y_persistencia(entorno, tmp_path):
    agente = AgenteQLearning(entorno)
    metricas = agente.entrenar(num_episodios=15)
    assert len(metricas.historial) == 15
    assert agente.epsilon < 1.0

    estado, _ = entorno.reset()
    accion = agente.seleccionar_accion(estado, entrenamiento=False)
    assert 0 <= accion < entorno.num_acciones

    ruta = str(tmp_path / "ql.npz")
    agente.guardar(ruta)
    otro = AgenteQLearning(entorno)
    otro.cargar(ruta)
    np.testing.assert_allclose(agente.Q, otro.Q)


def test_agente_sarsa_entrenamiento_y_persistencia(entorno, tmp_path):
    agente = AgenteSARSA(entorno)
    metricas = agente.entrenar(num_episodios=15)
    assert len(metricas.historial) == 15
    assert agente.epsilon < 1.0

    estado, _ = entorno.reset()
    accion = agente.seleccionar_accion(estado, entrenamiento=False)
    assert 0 <= accion < entorno.num_acciones

    ruta = str(tmp_path / "sarsa.npz")
    agente.guardar(ruta)
    otro = AgenteSARSA(entorno)
    otro.cargar(ruta)
    np.testing.assert_allclose(agente.Q, otro.Q)

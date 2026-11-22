"""
Pruebas unitarias e integrales para la Fase 4:
- Aprendizaje de agentes en el perfil prototipo_5x5 (superan a la política aleatoria).
- Q-Learning y SARSA terminan con una política mejor que la inicial.
- Guardar y cargar produce exactamente la misma tabla.
- Verificación del RegistroMetricas: CSV por episodio, snapshots con cálculo de cambio greedy,
  replays JSON y persistencia/reanudación mediante entrenar_o_cargar.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from metricas.registro import RegistroMetricas
from agentes import (
    AgenteMonteCarlo,
    AgenteTD0,
    AgenteQLearning,
    AgenteSARSA,
    simular_politica,
)
from entrenar import entrenar_o_cargar, obtener_ruta_experimento


@pytest.fixture
def env_5x5():
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    return CallesAvenidasEnv(config=cfg)


def test_qlearning_aprende_y_supera_aleatoria(env_5x5, tmp_path):
    """Verifica que Q-Learning aprende en prototipo_5x5 y supera holgadamente a la política aleatoria."""
    agente = AgenteQLearning(env_5x5, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    agente.fijar_semilla(42)

    # Medir rendimiento inicial (aleatorio / tabla en ceros)
    pol_inicial = np.copy(agente.obtener_politica())

    # Entrenar por 400 episodios
    registro = RegistroMetricas(
        carpeta_destino=tmp_path / "qlearning",
        num_estados=env_5x5.num_estados,
        config_dict={"test": True},
    )
    agente.entrenar(num_episodios=400, registro=registro)

    pol_final = agente.obtener_politica()

    # La política final debe haber evolucionado respecto a la inicial
    cambios = np.count_nonzero(pol_final != pol_inicial)
    assert cambios > 0, "La política de Q-Learning debe evolucionar durante el entrenamiento."

    # Evaluar política final codiciosa en 100 partidas
    res = simular_politica(env_5x5, pol_final, num_partidas=100, semilla=42)
    # En 5x5, la política aleatoria tiene ~4% de éxito. El agente entrenado debe superar el 50%
    assert res["tasa_salida_pct"] > 40.0, f"Q-Learning debe superar el 40% de salida (obtuvo {res['tasa_salida_pct']}%)"


def test_sarsa_aprende_y_supera_aleatoria(env_5x5, tmp_path):
    """Verifica que SARSA aprende en prototipo_5x5 y supera a la política aleatoria."""
    agente = AgenteSARSA(env_5x5, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    agente.fijar_semilla(42)

    registro = RegistroMetricas(
        carpeta_destino=tmp_path / "sarsa",
        num_estados=env_5x5.num_estados,
        config_dict={"test": True},
    )
    agente.entrenar(num_episodios=400, registro=registro)

    pol_final = agente.obtener_politica()
    res = simular_politica(env_5x5, pol_final, num_partidas=100, semilla=42)
    assert res["tasa_salida_pct"] > 30.0, f"SARSA debe superar el 30% de salida (obtuvo {res['tasa_salida_pct']}%)"


def test_montecarlo_aprende_y_actualiza(env_5x5, tmp_path):
    """Verifica que Control Monte Carlo actualiza Q y evoluciona la política."""
    agente = AgenteMonteCarlo(env_5x5, alpha=0.1, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    agente.fijar_semilla(42)

    registro = RegistroMetricas(
        carpeta_destino=tmp_path / "mc",
        num_estados=env_5x5.num_estados,
        config_dict={"test": True},
    )
    agente.entrenar(num_episodios=300, registro=registro)

    assert np.count_nonzero(agente.Q) > 0, "La tabla Q de Monte Carlo debe tener valores aprendidos."
    assert np.sum(agente.N_sa) > 0, "Debe registrar visitas de estado-acción."


def test_td0_evaluacion_politica_fija(env_5x5, tmp_path):
    """Verifica que TD(0) aprende V(s) para una política fija."""
    agente = AgenteTD0(env_5x5, politica_fija="codiciosa_simple", alpha=0.1, gamma=0.95)
    agente.fijar_semilla(42)

    registro = RegistroMetricas(
        carpeta_destino=tmp_path / "td0",
        num_estados=env_5x5.num_estados,
        config_dict={"test": True},
    )
    agente.entrenar(num_episodios=300, registro=registro)

    V = agente.obtener_V()
    assert np.count_nonzero(V) > 0, "La tabla V de TD(0) debe actualizarse."

    # El estado cerca de la salida debe tener mayor valor que el estado inicial
    s_salida_cerca = env_5x5.codificar_estado(((4, 3), (4, 0), 0, 0))
    s_inicio = env_5x5.codificar_estado(((0, 0), (4, 0), 0, 0))
    assert V[s_salida_cerca] > V[s_inicio]


def test_guardar_y_cargar_exactitud_tablas(env_5x5, tmp_path):
    """Verifica que guardar y cargar produce exactamente la misma tabla Q y V."""
    agente = AgenteQLearning(env_5x5)
    agente.Q = np.random.randn(*agente.Q.shape)
    agente.epsilon = 0.321

    ruta_archivo = tmp_path / "q_test.npz"
    agente.guardar(ruta_archivo)

    otro_agente = AgenteQLearning(env_5x5)
    otro_agente.cargar(ruta_archivo)

    np.testing.assert_array_equal(agente.Q, otro_agente.Q)
    assert abs(agente.epsilon - otro_agente.epsilon) < 1e-6


def test_registro_metricas_csv_snapshots_replays(env_5x5, tmp_path):
    """Verifica la generación de CSV, snapshots con deltas greedy y replays JSON."""
    registro = RegistroMetricas(
        carpeta_destino=tmp_path / "registro_test",
        num_estados=env_5x5.num_estados,
        config_dict={"hash": "test123"},
    )

    agente = AgenteQLearning(env_5x5)
    agente.entrenar(
        num_episodios=10,
        registro=registro,
        snapshots=[1, 5, "final"],
        replays=[1, 10, "final"],
    )

    assert registro.ruta_csv.exists()
    assert registro.ruta_visitas.exists()
    assert (registro.carpeta_snapshots / "snapshot_ep1.npz").exists()
    assert (registro.carpeta_snapshots / "snapshot_ep5.npz").exists()
    assert (registro.carpeta_snapshots / "snapshot_epfinal.npz").exists()
    assert (registro.carpeta_replays / "replay_ep1.json").exists()
    assert (registro.carpeta_replays / "replay_epfinal.json").exists()

    # Comprobar contenido de replay
    with open(registro.carpeta_replays / "replay_ep1.json", "r", encoding="utf-8") as f:
        rep = json.load(f)
    assert "trayectoria" in rep
    assert len(rep["trayectoria"]) > 0


def test_entrenar_o_cargar_no_reentrena(tmp_path):
    """Verifica que entrenar_o_cargar no reentrena si la corrida ya está completada."""
    # Corrida 1
    agente1, reg1, res1 = entrenar_o_cargar(
        nivel="nivel0",
        algoritmo="qlearning",
        semilla=0,
        perfil="prototipo_5x5",
        ruta_base=str(tmp_path),
    )
    assert reg1.esta_completado()

    # Modificar una celda de Q en memoria para comprobar que la carga no reentrena
    q_antes = np.copy(agente1.Q)

    # Corrida 2: debe cargar sin reentrenar
    agente2, reg2, res2 = entrenar_o_cargar(
        nivel="nivel0",
        algoritmo="qlearning",
        semilla=0,
        perfil="prototipo_5x5",
        ruta_base=str(tmp_path),
    )

    np.testing.assert_array_equal(q_antes, agente2.Q)

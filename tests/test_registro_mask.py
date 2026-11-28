import numpy as np
from pathlib import Path
from metricas.registro import RegistroMetricas
from entornos.calles_avenidas import CallesAvenidasEnv


def test_guardar_snapshot_aplica_mascara(tmp_path):
    env = CallesAvenidasEnv(perfil="nivel0")
    reg = RegistroMetricas(
        carpeta_destino=tmp_path / "exp1",
        num_estados=env.num_estados,
        config_dict={"nivel": 0},
    )

    # Q table with negative values everywhere on valid actions, but 0.0 on invalid
    # Action 0 (Arriba) in state 0 (raton at 0,0) is invalid (wall).
    s0 = env.codificar_estado(((0, 0), (1, 5), 0, 0))
    validas_s0 = env.acciones_validas(s0)
    assert 0 not in validas_s0  # Cannot go up from row 0

    Q = np.zeros((env.num_estados, 5), dtype=np.float64)
    # Give all actions in s0 a negative value except invalid action 0 which stays 0.0
    for a in validas_s0:
        Q[s0, a] = -5.0

    # Best valid action is set to -1.0 (e.g. Abajo, action 1)
    mejor_valida = validas_s0[0]
    Q[s0, mejor_valida] = -1.0

    # Save snapshot without passing explicit politica
    info = reg.guardar_snapshot(episodio=1, tabla_q=Q, epsilon=0.1, entorno=env)
    snap = np.load(info["archivo"])

    # Without mask, argmax would pick action 0 because 0.0 > -1.0
    # With mask, it MUST pick mejor_valida (-1.0)
    pol_guardada = snap["politica"]
    assert pol_guardada[s0] == mejor_valida
    assert pol_guardada[s0] != 0

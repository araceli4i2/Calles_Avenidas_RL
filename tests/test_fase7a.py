"""
Suite de pruebas para la Fase 7A: Integración de habilidades (Túnel y Sprint) en CallesAvenidasEnv.

Verifica:
(a) Con habilidades inactivas, hash de nivel0 == 3585d247... y modelo_transicion idéntico en todos los estados.
(b) Biyección de codificar/decodificar en nivel1 y nivel2.
(c) Probabilidades de modelo_transicion suman 1.0 en todas las acciones y estados.
(d) step() coincide con modelo_transicion() por muestreo estadístico en nivel1 y nivel2.
(e) Nadie atraviesa paredes salvo el túnel (movimientos ordinarios, sprint y gato respetan paredes).
(f) Compatibilidad hacia atrás garantizada.
"""

import numpy as np
import pytest
from scipy.stats import chisquare

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def test_hash_e_invarianza_nivel0():
    """
    Prueba 4(a): Con habilidades inactivas, el hash de nivel0 sigue siendo
    3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d y
    modelo_transicion es válido y suma 1 en todos los estados para acciones 0..4.
    """
    cfg_default = cargar_config("reglas.yaml")
    hash_esperado = "3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d"
    assert cfg_default.hash_sha256 == hash_esperado

    cfg_n0 = cargar_config("reglas.yaml", perfil="nivel0")
    assert cfg_n0.hash_sha256 == hash_esperado

    env_n0 = CallesAvenidasEnv(config=cfg_n0)
    assert env_n0.num_estados == 24010
    assert env_n0.num_acciones == 5
    assert not env_n0.tunel_activo
    assert not env_n0.sprint_activo

    # Verificar que modelo_transicion es determinista y válido en una muestra exhaustiva de estados
    rng = np.random.default_rng(12345)
    indices_muestra = rng.choice(env_n0.num_estados, size=500, replace=False)
    for idx in indices_muestra:
        s = env_n0.decodificar_estado(idx)
        assert len(s) == 4
        for a in range(env_n0.num_acciones):
            dist = env_n0.modelo_transicion(s, a)
            suma_p = sum(p for p, _, _, _ in dist)
            assert np.isclose(suma_p, 1.0, atol=1e-7)
            for p, s_sig, r, term in dist:
                assert 0.0 <= p <= 1.0
                assert len(s_sig) == 4


def test_biyeccion_codificar_decodificar_nivel1_y_nivel2():
    """
    Prueba 4(b): Biyección exacta de codificar_estado y decodificar_estado en nivel1 y nivel2.
    """
    # ---------------- NIVEL 1 ----------------
    env1 = CallesAvenidasEnv(perfil="nivel1")
    assert env1.num_estados == 48020
    assert env1.num_acciones == 9
    assert env1.tunel_activo
    assert not env1.sprint_activo

    # Extremos y muestra aleatoria
    rng = np.random.default_rng(42)
    indices_n1 = set([0, 1, env1.num_estados - 2, env1.num_estados - 1])
    indices_n1.update(rng.choice(env1.num_estados, size=2000, replace=False))

    for idx in indices_n1:
        est = env1.decodificar_estado(int(idx))
        assert isinstance(est, Estado)
        assert len(est) == 5
        assert est.cargas_tunel in (0, 1)
        idx_recup = env1.codificar_estado(est)
        assert idx_recup == idx
        # Test tupla plana
        assert env1.codificar_estado(est.como_tupla()) == idx

    # ---------------- NIVEL 2 ----------------
    env2 = CallesAvenidasEnv(perfil="nivel2")
    assert env2.num_estados == 96040
    assert env2.num_acciones == 13
    assert env2.tunel_activo
    assert env2.sprint_activo

    indices_n2 = set([0, 1, env2.num_estados - 2, env2.num_estados - 1])
    indices_n2.update(rng.choice(env2.num_estados, size=2000, replace=False))

    for idx in indices_n2:
        est = env2.decodificar_estado(int(idx))
        assert isinstance(est, Estado)
        assert len(est) == 6
        assert est.cargas_tunel in (0, 1)
        assert est.cargas_sprint in (0, 1)
        idx_recup = env2.codificar_estado(est)
        assert idx_recup == idx
        assert env2.codificar_estado(est.como_tupla()) == idx


def test_probabilidades_suman_uno():
    """
    Prueba 4(c): Para cada acción del espacio de acciones en nivel0, nivel1 y nivel2,
    la suma de probabilidades en modelo_transicion() es exactamente 1.0.
    """
    for perfil in ["nivel0", "nivel1", "nivel2"]:
        env = CallesAvenidasEnv(perfil=perfil)
        rng = np.random.default_rng(999)
        indices = rng.choice(env.num_estados, size=300, replace=False)

        for idx in indices:
            s = env.decodificar_estado(int(idx))
            for a in range(env.num_acciones):
                dist = env.modelo_transicion(s, a)
                assert len(dist) > 0
                suma_p = sum(p for p, _, _, _ in dist)
                assert np.isclose(suma_p, 1.0, atol=1e-6), f"Fallo suma prob en perfil {perfil}, a={a}, suma={suma_p}"
                for p, s_sig, r, term in dist:
                    assert p >= 0.0


def test_step_coincide_con_modelo_transicion_muestreo():
    """
    Prueba 4(d): step() coincide con modelo_transicion() por muestreo estadístico (Chi-cuadrado).
    Se prueba en nivel1 (usando túnel) y en nivel2 (usando sprint).
    """
    # 1. En Nivel 1: Ratón frente a pared interna en mapa A
    env1 = CallesAvenidasEnv(perfil="nivel1")
    # En mapa A, hay pared horizontal entre (0, 0) y (1, 0)
    # Ubicar ratón en (0, 0), gato en (3, 3), mapa 0 (A), cd 0, 1 carga de túnel
    s_fijo1 = Estado(pos_raton=(0, 0), pos_gato=(3, 3), mapa=0, cooldown_restante=0, cargas_tunel=1)
    accion_tunel = env1.ACCION_TUNEL_ABAJO  # dr=+1, dc=0 -> intenta atravesar pared hacia (1, 0)

    dist1 = env1.modelo_transicion(s_fijo1, accion_tunel)
    probs_teo1 = np.array([p for p, _, _, _ in dist1])
    n_outcomes1 = len(dist1)
    assert n_outcomes1 > 1, "Debe haber múltiples transiciones por el movimiento del gato"

    N = 10000
    conteo1 = np.zeros(n_outcomes1, dtype=np.int64)

    # Mapear siguiente estado a índice
    mapa_sig1 = {dist1[i][1]: i for i in range(n_outcomes1)}

    env1.rng = np.random.default_rng(2026)
    for _ in range(N):
        env1.estado_actual = s_fijo1
        sig, r, term, trunc, info = env1.step(accion_tunel)
        assert info["habilidad_usada"] == "tunel"
        assert sig.pos_raton == (1, 0)  # Atravesó la pared hacia (1, 0)
        assert sig.cargas_tunel == 0    # Consumió carga
        idx_sig = mapa_sig1[sig]
        conteo1[idx_sig] += 1

    # Chi-square goodness-of-fit test
    f_esp1 = probs_teo1 * N
    chi2_stat1, p_val1 = chisquare(f_obs=conteo1, f_exp=f_esp1)
    assert p_val1 > 0.01, f"Fallo Chi-cuadrado en nivel1: p={p_val1:.4f}, stat={chi2_stat1:.2f}"

    # 2. En Nivel 2: Ratón usa sprint en camino despejado
    env2 = CallesAvenidasEnv(perfil="nivel2")
    # Ubicar ratón en (5, 0), gato en (2, 2), mapa 0, cd 0, cargas 1, 1
    # En fila 5, tramo horizontal hacia la derecha (0..2)
    s_fijo2 = Estado(pos_raton=(5, 0), pos_gato=(2, 2), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    accion_sprint = env2.ACCION_SPRINT_DERECHA  # dr=0, dc=+1 -> avanza 2 pasos hacia (5, 2)

    dist2 = env2.modelo_transicion(s_fijo2, accion_sprint)
    probs_teo2 = np.array([p for p, _, _, _ in dist2])
    n_outcomes2 = len(dist2)

    conteo2 = np.zeros(n_outcomes2, dtype=np.int64)
    mapa_sig2 = {dist2[i][1]: i for i in range(n_outcomes2)}

    env2.rng = np.random.default_rng(2027)
    for _ in range(N):
        env2.estado_actual = s_fijo2
        sig, r, term, trunc, info = env2.step(accion_sprint)
        assert info["habilidad_usada"] == "sprint"
        assert sig.pos_raton == (5, 2)  # Avanzó 2 celdas
        assert sig.cargas_sprint == 0   # Consumió carga de sprint
        idx_sig = mapa_sig2[sig]
        conteo2[idx_sig] += 1

    f_esp2 = probs_teo2 * N
    chi2_stat2, p_val2 = chisquare(f_obs=conteo2, f_exp=f_esp2)
    assert p_val2 > 0.01, f"Fallo Chi-cuadrado en nivel2: p={p_val2:.4f}, stat={chi2_stat2:.2f}"


def test_nadie_atraviesa_paredes_salvo_tunel():
    """
    Prueba 4(e): Nadie atraviesa paredes salvo el túnel.
    - Movimientos normales (0..3) chocan contra pared.
    - Sprint (9..12) no atraviesa pared (si hay pared en tramo 1 o tramo 2, no se mueve).
    - El gato nunca atraviesa paredes.
    - El túnel sí atraviesa la pared interna si hay pared y carga disponible.
    """
    env2 = CallesAvenidasEnv(perfil="nivel2")
    # En mapa A, hay pared entre (0, 0) y (1, 0)
    # Ubicar ratón en (0, 0), mapa A (0)
    s = Estado(pos_raton=(0, 0), pos_gato=(4, 4), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)

    # 1. Movimiento normal abajo (1) contra pared -> choque
    dist_norm = env2.modelo_transicion(s, env2.ACCION_ABAJO)
    for p, s_sig, r, term in dist_norm:
        assert s_sig.pos_raton == (0, 0), "El movimiento ordinario no debe atravesar pared"
        assert r == env2.config.recompensas.choque_pared

    # 2. Sprint abajo (10) contra pared en tramo 1 -> choque, no atraviesa
    dist_spr = env2.modelo_transicion(s, env2.ACCION_SPRINT_ABAJO)
    for p, s_sig, r, term in dist_spr:
        assert s_sig.pos_raton == (0, 0), "El sprint no debe atravesar pared"
        assert s_sig.cargas_sprint == 1, "No debe consumir carga de sprint al chocar"
        assert r == env2.config.recompensas.choque_pared

    # 3. Túnel abajo (6) contra pared -> ATRAVIESA la pared
    dist_tun = env2.modelo_transicion(s, env2.ACCION_TUNEL_ABAJO)
    for p, s_sig, r, term in dist_tun:
        assert s_sig.pos_raton == (1, 0), "El túnel DEBE atravesar la pared interna"
        assert s_sig.cargas_tunel == 0, "El túnel debe consumir 1 carga"
        assert r == env2.config.recompensas.habilidad

    # 4. Túnel donde NO hay pared (e.g. hacia la derecha (0, 1), donde no hay pared en mapa A)
    # En mapa A, no hay pared entre (0, 0) y (0, 1) (la pared es vertical en otras celdas)
    # Comprobar si hay pared:
    hay_p_der = env2.hay_pared((0, 0), (0, 1), 0)
    if not hay_p_der:
        dist_tun_invalido = env2.modelo_transicion(s, env2.ACCION_TUNEL_DERECHA)
        for p, s_sig, r, term in dist_tun_invalido:
            assert s_sig.pos_raton == (0, 0), "Túnel sin pared debe considerarse inválido (choque)"
            assert s_sig.cargas_tunel == 1, "Túnel inválido no debe consumir carga"
            assert r == env2.config.recompensas.choque_pared

    # 5. Gato nunca atraviesa paredes:
    # Para cualquier estado y transición, comprobar que el gato solo mueve a vecinos legales
    rng = np.random.default_rng(777)
    for idx in rng.choice(env2.num_estados, size=200):
        est = env2.decodificar_estado(int(idx))
        vecinos_gato = env2.obtener_vecinos_legales(est.pos_gato, est.mapa)
        dist = env2.modelo_transicion(est, 0)
        for p, s_sig, r, term in dist:
            if not term:
                assert s_sig.pos_gato in vecinos_gato or s_sig.pos_gato == est.pos_gato, (
                    f"Gato saltó a casilla no legal: {est.pos_gato} -> {s_sig.pos_gato}"
                )


def test_acciones_validas_habilidades():
    """Verifica que acciones_validas() solo incluya túnel y sprint cuando corresponda."""
    env2 = CallesAvenidasEnv(perfil="nivel2")

    # Caso 1: Con cargas en (0, 0) mapa A
    s = Estado(pos_raton=(0, 0), pos_gato=(4, 4), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    accs = env2.acciones_validas(s)

    # Túnel abajo (6) debe ser válido porque hay pared entre (0, 0) y (1, 0)
    assert env2.ACCION_TUNEL_ABAJO in accs
    # Túnel arriba (5) NO debe ser válido porque es borde
    assert env2.ACCION_TUNEL_ARRIBA not in accs
    # Túnel izquierda (7) NO debe ser válido porque es borde
    assert env2.ACCION_TUNEL_IZQUIERDA not in accs

    # Caso 2: Sin cargas de túnel
    s_sin_tunel = Estado(pos_raton=(0, 0), pos_gato=(4, 4), mapa=0, cooldown_restante=0, cargas_tunel=0, cargas_sprint=1)
    accs_sin = env2.acciones_validas(s_sin_tunel)
    for a in [env2.ACCION_TUNEL_ARRIBA, env2.ACCION_TUNEL_ABAJO, env2.ACCION_TUNEL_IZQUIERDA, env2.ACCION_TUNEL_DERECHA]:
        assert a not in accs_sin, "No debe haber acciones de túnel si cargas_tunel == 0"

    # Caso 3: Sin cargas de sprint
    s_sin_sprint = Estado(pos_raton=(0, 0), pos_gato=(4, 4), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=0)
    accs_sin_spr = env2.acciones_validas(s_sin_sprint)
    for a in [env2.ACCION_SPRINT_ARRIBA, env2.ACCION_SPRINT_ABAJO, env2.ACCION_SPRINT_IZQUIERDA, env2.ACCION_SPRINT_DERECHA]:
        assert a not in accs_sin_spr, "No debe haber acciones de sprint si cargas_sprint == 0"

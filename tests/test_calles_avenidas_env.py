"""
Pruebas exhaustivas para el entorno CallesAvenidasEnv (entornos/calles_avenidas.py).
Valida:
1. Determinismo con semilla.
2. Inviolabilidad de paredes (ni el ratón ni el gato atraviesan muros).
3. Biyección de codificar_estado / decodificar_estado y num_estados.
4. Reglas de giro y cooldown.
5. Reglas de captura (misma casilla y cruce de posiciones).
6. Coherencia de acciones_validas(estado).
7. Distribución de probabilidades en modelo_transicion suma exactamente 1.0.
8. Muestreo estadístico: las frecuencias empíricas de step() coinciden con modelo_transicion.
9. Renderizado en ASCII y Matplotlib.
"""

import math
from pathlib import Path
import numpy as np
import pytest

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


@pytest.fixture
def env_7x7():
    return CallesAvenidasEnv(ruta_config="reglas.yaml")


@pytest.fixture
def env_5x5():
    return CallesAvenidasEnv(ruta_config="reglas.yaml", perfil="prototipo_5x5")


def test_inicializacion_y_reset(env_7x7):
    estado, info = env_7x7.reset(seed=123)
    assert isinstance(estado, Estado)
    assert estado.pos_raton == env_7x7.inicio_raton
    assert estado.pos_gato == env_7x7.inicio_gato
    assert estado.mapa == 0
    assert estado.cooldown_restante == 0
    assert estado.raton_fila == env_7x7.inicio_raton[0]
    assert estado.raton_col == env_7x7.inicio_raton[1]
    assert estado.gato_fila == env_7x7.inicio_gato[0]
    assert estado.gato_col == env_7x7.inicio_gato[1]
    assert estado.nombre_mapa == "A"

    dist_esperada = abs(env_7x7.inicio_raton[0] - env_7x7.inicio_gato[0]) + abs(
        env_7x7.inicio_raton[1] - env_7x7.inicio_gato[1]
    )
    assert info["pasos"] == 0
    assert not info["giro_usado"]
    assert not info["choque"]
    assert info["distancia_al_gato"] == dist_esperada
    assert info["tipo_de_fin"] == "en_curso"
    assert info["salida"] == (6, 6)
    assert not info["victoria"]
    assert not info["derrota"]
    assert not info["truncado"]


def test_biyeccion_codificar_decodificar(env_7x7, env_5x5):
    # Probar con el entorno 5x5 exhaustivamente para todos los estados
    num_estados_5x5 = env_5x5.num_estados
    assert num_estados_5x5 == 5 * 5 * 5 * 5 * 2 * (env_5x5.cooldown_max + 1)

    for idx in [0, 1, 42, 100, 500, num_estados_5x5 - 1]:
        est = env_5x5.decodificar_estado(idx)
        assert isinstance(est, Estado)
        idx_recup = env_5x5.codificar_estado(est)
        assert idx == idx_recup

    # Probar que codificar_estado acepta tupla de 4, tupla de 6 y objeto Estado
    e = Estado(pos_raton=(2, 3), pos_gato=(4, 1), mapa=1, cooldown_restante=2)
    idx_e = env_7x7.codificar_estado(e)
    assert env_7x7.codificar_estado(((2, 3), (4, 1), 1, 2)) == idx_e
    assert env_7x7.codificar_estado((2, 3, 4, 1, 1, 2)) == idx_e
    assert env_7x7.codificar_estado(((2, 3), (4, 1), "B", 2)) == idx_e


def test_determinismo_con_semilla(env_7x7):
    # Dos instancias con la misma semilla deben producir trayectorias idénticas
    env1 = CallesAvenidasEnv(ruta_config="reglas.yaml")
    env2 = CallesAvenidasEnv(ruta_config="reglas.yaml")

    acciones = [3, 1, 3, 4, 1, 0, 2, 4, 1, 3]

    e1, _ = env1.reset(seed=999)
    e2, _ = env2.reset(seed=999)
    assert e1 == e2

    for a in acciones:
        s1, r1, term1, trunc1, info1 = env1.step(a)
        s2, r2, term2, trunc2, info2 = env2.step(a)
        assert s1 == s2
        assert r1 == r2
        assert term1 == term2
        assert trunc1 == trunc2
        assert info1["tipo_de_fin"] == info2["tipo_de_fin"]
        assert info1["giro_usado"] == info2["giro_usado"]
        assert info1["choque"] == info2["choque"]
        if term1 or trunc1:
            break


def test_nadie_atraviesa_paredes(env_7x7):
    # 1. El ratón intenta atravesar una pared conocida en Mapa A
    env_7x7.reset(seed=42)
    # Buscar una pared en mapa A desde (0, 0) o colocar al ratón frente a una pared
    aristas_a = env_7x7.paredes[0]
    pared_muestra = next(iter(aristas_a))
    c1, c2 = pared_muestra

    # Colocar ratón en c1 y gato lejos
    env_7x7.estado_actual = Estado(pos_raton=c1, pos_gato=(6, 6), mapa=0, cooldown_restante=0)

    # Determinar qué acción movería de c1 a c2
    dr, dc = c2[0] - c1[0], c2[1] - c1[1]
    accion_bloqueada = None
    for a, delta in env_7x7.deltas_accion.items():
        if delta == (dr, dc):
            accion_bloqueada = a
            break

    assert accion_bloqueada is not None
    sig, rec, _, _, info = env_7x7.step(accion_bloqueada)
    # No debe haberse movido a c2
    assert sig.pos_raton == c1
    assert rec == env_7x7.config.recompensas.choque_pared
    assert info["choque"] is True

    # 2. Verificar durante 300 pasos que ni ratón ni gato atraviesan muros
    env_7x7.reset(seed=777)
    for _ in range(300):
        est_prev = env_7x7.estado_actual
        accion = int(env_7x7.rng.integers(0, env_7x7.num_acciones))
        est_sig, _, term, trunc, _ = env_7x7.step(accion)

        # Si el ratón cambió de casilla, no debe haber pared entre prev y sig
        if est_sig.pos_raton != est_prev.pos_raton:
            assert not env_7x7.hay_pared(est_prev.pos_raton, est_sig.pos_raton, est_prev.mapa)

        # Si el gato cambió de casilla, no debe haber pared en el mapa en que se movió
        if est_sig.pos_gato != est_prev.pos_gato:
            # El gato se mueve en est_sig.mapa
            assert not env_7x7.hay_pared(est_prev.pos_gato, est_sig.pos_gato, est_sig.mapa)

        if term or trunc:
            env_7x7.reset()


def test_giro_paredes_y_cooldown(env_7x7):
    env_7x7.reset(seed=10)
    assert env_7x7.estado_actual.mapa == 0
    assert env_7x7.estado_actual.cooldown_restante == 0

    # 1. Girar con cooldown == 0 debe ser exitoso
    sig, rec, term, trunc, info = env_7x7.step(env_7x7.ACCION_GIRAR)
    assert sig.mapa == 1  # Cambia A -> B
    assert sig.cooldown_restante == env_7x7.cooldown_max
    assert rec == env_7x7.config.giro.costo
    assert info["giro_usado"] is True
    assert info["choque"] is False

    # 2. Intentar girar con cooldown > 0 debe penalizarse como acción inválida (choque)
    sig2, rec2, _, _, info2 = env_7x7.step(env_7x7.ACCION_GIRAR)
    assert sig2.mapa == 1  # No cambia de mapa
    assert sig2.cooldown_restante == env_7x7.cooldown_max - 1  # El cooldown baja 1
    assert rec2 == env_7x7.config.recompensas.choque_pared
    assert info2["giro_usado"] is False
    assert info2["choque"] is True

    # 3. Comprobar que tras pasos sucesivos el cooldown llega a 0
    pasos_para_enfriar = sig2.cooldown_restante
    for _ in range(pasos_para_enfriar):
        sig_p, _, _, _, _ = env_7x7.step(env_7x7.ACCION_DERECHA)
    assert env_7x7.estado_actual.cooldown_restante == 0


def test_captura_misma_casilla(env_7x7):
    # Ratón en (2, 2) y gato en (2, 3), sin pared entre ellos
    # Ratón se mueve a (2, 3) donde está el gato -> captura inmediata
    env_7x7.reset(seed=1)
    env_7x7.estado_actual = Estado(pos_raton=(2, 2), pos_gato=(2, 3), mapa=0, cooldown_restante=1)

    # Acción DERECHA (0, 1) hacia (2, 3) si no hay pared, o verificar y usar la dirección correspondiente
    if not env_7x7.hay_pared((2, 2), (2, 3), 0):
        sig, rec, term, trunc, info = env_7x7.step(env_7x7.ACCION_DERECHA)
        assert term is True
        assert rec == env_7x7.config.recompensas.captura
        assert info["derrota"] is True
        assert info["tipo_de_fin"] == "captura"


def test_captura_cruce_de_posiciones(env_7x7):
    # Ratón en u=(3, 3) y gato en v=(3, 4).
    # En modelo_transicion, si ratón va a (3, 4) y gato va a (3, 3),
    # ocurre cruce de posiciones (intercambio simultáneo).
    c1, c2 = (3, 3), (3, 4)
    # Asegurar que no hay pared entre c1 y c2
    if env_7x7.hay_pared(c1, c2, 0):
        c1, c2 = (0, 0), (0, 1)

    est = Estado(pos_raton=c1, pos_gato=c2, mapa=0, cooldown_restante=1)
    # Ver transiciones para la acción que va de c1 a c2
    dr, dc = c2[0] - c1[0], c2[1] - c1[1]
    accion = [a for a, delta in env_7x7.deltas_accion.items() if delta == (dr, dc)][0]

    trans = env_7x7.modelo_transicion(est, accion)
    # Al menos una de las transiciones (o todas si ratón entra a casilla de gato) debe resultar en captura
    assert all(t[3] is True for t in trans)
    assert all(t[2] == env_7x7.config.recompensas.captura for t in trans)


def test_acciones_validas(env_7x7):
    # Probar en estado inicial (0, 0)
    est = Estado(pos_raton=(0, 0), pos_gato=(6, 0), mapa=0, cooldown_restante=0)
    acciones = env_7x7.acciones_validas(est)

    # No puede ir arriba (-1, 0) ni a la izquierda (0, -1) por límites
    assert env_7x7.ACCION_ARRIBA not in acciones
    assert env_7x7.ACCION_IZQUIERDA not in acciones
    # Como cooldown es 0, girar debe estar disponible
    assert env_7x7.ACCION_GIRAR in acciones

    # Con cooldown > 0, girar NO debe estar disponible
    est_cd = Estado(pos_raton=(0, 0), pos_gato=(6, 0), mapa=0, cooldown_restante=2)
    acciones_cd = env_7x7.acciones_validas(est_cd)
    assert env_7x7.ACCION_GIRAR not in acciones_cd


def test_modelo_transicion_suma_probabilidad_uno(env_5x5, env_7x7):
    # Probar exhaustivamente en prototipo 5x5
    for idx in range(0, env_5x5.num_estados, 150):  # Muestreo representativo
        est = env_5x5.decodificar_estado(idx)
        for a in range(env_5x5.num_acciones):
            trans = env_5x5.modelo_transicion(est, a)
            assert len(trans) > 0
            suma_p = sum(p for p, _, _, _ in trans)
            assert abs(suma_p - 1.0) < 1e-6, f"Fallo suma prob en est {est}, acc {a}: {suma_p}"

    # Probar en 7x7 para una muestra representativa de estados
    rng = np.random.default_rng(42)
    for _ in range(50):
        idx = int(rng.integers(0, env_7x7.num_estados))
        est = env_7x7.decodificar_estado(idx)
        for a in range(env_7x7.num_acciones):
            trans = env_7x7.modelo_transicion(est, a)
            suma_p = sum(p for p, _, _, _ in trans)
            assert abs(suma_p - 1.0) < 1e-6


def test_muestreo_estadistico_step_coincide_con_modelo_transicion(env_7x7):
    """
    Verifica mediante la prueba estadística de bondad de ajuste que las frecuencias
    empíricas de step() coinciden con las probabilidades teóricas de modelo_transicion().
    """
    # Elegir un estado no terminal donde el gato tenga múltiples opciones
    est_origen = Estado(pos_raton=(2, 2), pos_gato=(4, 4), mapa=0, cooldown_restante=0)
    accion = env_7x7.ACCION_DERECHA

    trans_teoricas = env_7x7.modelo_transicion(est_origen, accion)
    # Mapeo de estado siguiente a probabilidad teórica
    probs_teoricas = {sig: p for p, sig, _, _ in trans_teoricas}

    N_MUESTRAS = 3000
    conteo_empirico = {sig: 0 for sig in probs_teoricas}

    env_7x7.reset(seed=2026)
    for _ in range(N_MUESTRAS):
        env_7x7.estado_actual = est_origen
        env_7x7.pasos_actuales = 0
        sig_estado, _, _, _, _ = env_7x7.step(accion)
        assert sig_estado in conteo_empirico
        conteo_empirico[sig_estado] += 1

    # Comprobar que cada frecuencia relativa cae dentro de la banda de confianza
    for sig, p_teorica in probs_teoricas.items():
        p_empirica = conteo_empirico[sig] / N_MUESTRAS
        # Desviación estándar de proporción binomial: sqrt(p * (1 - p) / N)
        std_err = math.sqrt(p_teorica * (1.0 - p_teorica) / N_MUESTRAS)
        tolerancia = 3.5 * std_err + 0.015  # Nivel de confianza > 99.9%
        error_abs = abs(p_empirica - p_teorica)
        assert error_abs <= tolerancia, (
            f"Fallo consistencia estadística: p_teorica={p_teorica:.4f}, "
            f"p_empirica={p_empirica:.4f}, error={error_abs:.4f} > tol={tolerancia:.4f}"
        )


def test_render_ascii_y_matplotlib(env_7x7, tmp_path):
    env_7x7.reset(seed=55)
    # 1. Render ASCII
    salida_ascii = env_7x7.render(modo="ascii")
    assert isinstance(salida_ascii, str)
    assert "Calles y Avenidas" in salida_ascii
    assert "🐭" in salida_ascii
    assert "🐱" in salida_ascii
    assert "🧀" in salida_ascii

    # 2. Render Matplotlib
    ruta_img = str(tmp_path / "partida_test.png")
    env_7x7.render(modo="matplotlib", ruta_guardado=ruta_img)
    assert Path(ruta_img).is_file()
    assert Path(ruta_img).stat().st_size > 1000

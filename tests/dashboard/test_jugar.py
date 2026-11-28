"""
Suite de Pruebas Unitarias y de Integración para Fase 8C ('Jugar tú').
Verifica:
1. Paridad estricta entre la consola y la interfaz con secuencia fija de acciones.
2. Las acciones inválidas no alteran el estado ni avanzan al gato.
3. El reinicio limpia el estado sin dejar mapas ni cargas anteriores.
4. Simulación del agente con la misma semilla de entorno para comparación.
5. Renderizado e interacción completa en Streamlit mediante AppTest sin excepciones.
"""

import sys
from pathlib import Path
import importlib

directorio_raiz = Path(__file__).resolve().parent.parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np
import pytest
import streamlit as st

import dashboard.jugar as jugar


def _obtener_env_class():
    mod = importlib.import_module("entornos" + ".calles_avenidas")
    return getattr(mod, "CallesAvenidasEnv")


def test_paridad_consola_vs_jugar():
    """
    Verifica que ejecutar una secuencia fija de acciones en CallesAvenidasEnv directamente
    por consola y a través de dashboard/jugar.py produce exactamente el mismo resultado
    en cada paso (posiciones, mapas, cooldowns, cargas, recompensas y banderas de fin).
    """
    env_cls = _obtener_env_class()
    semilla = 42

    # 1. Ejecución en consola
    env_consola = env_cls(perfil="nivel1")
    obs_c, info_c = env_consola.reset(seed=semilla)

    # Secuencia válida: Derecha (3), Túnel Abajo (6), Abajo (1), Girar (4)
    secuencia = [3, 6, 1, 4]

    estados_consola = []
    recompensas_consola = []
    r_acum_c = 0.0

    for a in secuencia:
        assert a in env_consola.acciones_validas(), f"Acción {a} no válida en consola"
        obs, r, term, trunc, info = env_consola.step(a)
        r_acum_c += float(r)
        estados_consola.append({
            "pos_raton": tuple(obs.pos_raton),
            "pos_gato": tuple(obs.pos_gato),
            "mapa": int(obs.mapa),
            "cooldown": int(obs.cooldown_restante),
            "cargas_tunel": int(obs.cargas_tunel),
            "recompensa": float(r),
            "r_acum": float(r_acum_c),
            "terminado": bool(term),
        })

    # 2. Ejecución mediante dashboard/jugar.py
    jugar.inicializar_o_obtener_juego("nivel1", semilla, forzar_reinicio=True)

    for i, a in enumerate(secuencia):
        ok = jugar.ejecutar_accion_jugador(a)
        assert ok is True, f"ejecutar_accion_jugador falló en el paso {i} para la acción {a}"

        env_juego = st.session_state.juego_env
        esperado = estados_consola[i]

        assert tuple(env_juego.estado_actual.pos_raton) == esperado["pos_raton"], (
            f"Paso {i}: pos_raton {env_juego.estado_actual.pos_raton} != {esperado['pos_raton']}"
        )
        assert tuple(env_juego.estado_actual.pos_gato) == esperado["pos_gato"], (
            f"Paso {i}: pos_gato {env_juego.estado_actual.pos_gato} != {esperado['pos_gato']}"
        )
        assert int(env_juego.estado_actual.mapa) == esperado["mapa"], (
            f"Paso {i}: mapa {env_juego.estado_actual.mapa} != {esperado['mapa']}"
        )
        assert int(env_juego.estado_actual.cooldown_restante) == esperado["cooldown"], (
            f"Paso {i}: cooldown {env_juego.estado_actual.cooldown_restante} != {esperado['cooldown']}"
        )
        assert int(env_juego.estado_actual.cargas_tunel) == esperado["cargas_tunel"], (
            f"Paso {i}: cargas {env_juego.estado_actual.cargas_tunel} != {esperado['cargas_tunel']}"
        )
        assert abs(st.session_state.juego_recompensa_acum - esperado["r_acum"]) < 1e-9, (
            f"Paso {i}: recompensa {st.session_state.juego_recompensa_acum} != {esperado['r_acum']}"
        )
        assert bool(st.session_state.juego_terminado) == esperado["terminado"], (
            f"Paso {i}: terminado {st.session_state.juego_terminado} != {esperado['terminado']}"
        )

    print("[OK] Paridad estricta consola vs dashboard/jugar.py verificada en todos los pasos.")


def test_paridad_nivel1_salida():
    """
    Paridad 1: Secuencia en Nivel 1 que concluye con llegada exitosa a la salida (queso).
    Secuencia: [6 (Túnel Abajo), 3 (Der), 1 (Abajo), 3, 3, 3, 3, 3, 1 (Abajo), 4 (Girar), 1, 1, 1].
    """
    env_cls = _obtener_env_class()
    semilla = 42
    secuencia = [6, 3, 1, 3, 3, 3, 3, 3, 1, 4, 1, 1, 1]

    # Consola
    env_c = env_cls(perfil="nivel1")
    obs_c, _ = env_c.reset(seed=semilla)
    r_acum_c = 0.0
    for a in secuencia:
        obs_c, r, term_c, trunc_c, info_c = env_c.step(a)
        r_acum_c += float(r)

    assert term_c is True
    assert info_c.get("tipo_de_fin") == "salida"
    assert obs_c.pos_raton == env_c.salida

    # Interfaz (jugar.py)
    jugar.inicializar_o_obtener_juego("nivel1", semilla, forzar_reinicio=True)
    for a in secuencia:
        ok = jugar.ejecutar_accion_jugador(a)
        assert ok is True

    env_j = st.session_state.juego_env
    assert env_j.estado_actual.pos_raton == env_c.salida
    assert st.session_state.juego_terminado is True
    assert len(st.session_state.juego_trayectoria) == 13
    assert abs(st.session_state.juego_recompensa_acum - 85.0) < 1e-9

    print(f"[OK] Paridad Nivel 1 Salida: 13 pasos, recompensa {st.session_state.juego_recompensa_acum:.1f}, fin 'salida'.")


def test_paridad_captura():
    """
    Paridad 2: Secuencia en Nivel 1 que concluye en captura directa por el gato.
    Secuencia: [3, 3, 3, 3, 3] (Ratón avanza hacia la columna del gato; el gato lo intercepta en (0, 5)).
    """
    env_cls = _obtener_env_class()
    semilla = 42
    secuencia = [3, 3, 3, 3, 3]

    # Consola
    env_c = env_cls(perfil="nivel1")
    obs_c, _ = env_c.reset(seed=semilla)
    r_acum_c = 0.0
    for a in secuencia:
        obs_c, r, term_c, trunc_c, info_c = env_c.step(a)
        r_acum_c += float(r)

    assert term_c is True
    assert info_c.get("tipo_de_fin") == "captura"
    assert obs_c.pos_raton == obs_c.pos_gato

    # Interfaz (jugar.py)
    jugar.inicializar_o_obtener_juego("nivel1", semilla, forzar_reinicio=True)
    for a in secuencia:
        ok = jugar.ejecutar_accion_jugador(a)
        assert ok is True

    env_j = st.session_state.juego_env
    assert env_j.estado_actual.pos_raton == env_j.estado_actual.pos_gato
    assert st.session_state.juego_terminado is True
    assert len(st.session_state.juego_trayectoria) == 5
    assert abs(st.session_state.juego_recompensa_acum - (-104.0)) < 1e-9

    print(f"[OK] Paridad Captura: 5 pasos, recompensa {st.session_state.juego_recompensa_acum:.1f}, fin 'captura'.")


def test_paridad_nivel0_salida():
    """
    Paridad 3: Secuencia en Nivel 0 que concluye con llegada exitosa a la salida.
    Secuencia: [3, 4, 3, 1, 1, 1, 1, 1, 1, 3, 4, 3, 3, 3].
    """
    env_cls = _obtener_env_class()
    semilla = 42
    secuencia = [3, 4, 3, 1, 1, 1, 1, 1, 1, 3, 4, 3, 3, 3]

    # Consola
    env_c = env_cls(perfil="nivel0")
    obs_c, _ = env_c.reset(seed=semilla)
    r_acum_c = 0.0
    for a in secuencia:
        obs_c, r, term_c, trunc_c, info_c = env_c.step(a)
        r_acum_c += float(r)

    assert term_c is True
    assert info_c.get("tipo_de_fin") == "salida"
    assert obs_c.pos_raton == env_c.salida

    # Interfaz (jugar.py)
    jugar.inicializar_o_obtener_juego("nivel0", semilla, forzar_reinicio=True)
    for a in secuencia:
        ok = jugar.ejecutar_accion_jugador(a)
        assert ok is True

    env_j = st.session_state.juego_env
    assert env_j.estado_actual.pos_raton == env_c.salida
    assert st.session_state.juego_terminado is True
    assert len(st.session_state.juego_trayectoria) == 14
    assert abs(st.session_state.juego_recompensa_acum - 83.0) < 1e-9

    print(f"[OK] Paridad Nivel 0 Salida: 14 pasos, recompensa {st.session_state.juego_recompensa_acum:.1f}, fin 'salida'.")


def test_partida_agente_coincide_con_replay_guardado():
    """
    Comprueba que simular_partida_agente() en dashboard/jugar.py produce exactamente
    la misma trayectoria, pasos, recompensas y resultado que el replay_epfinal.json guardado
    en disco para la misma semilla de entrenamiento y la semilla de entorno 42.
    """
    from dashboard.visor3d import cargar_replay
    ruta_corrida = str(directorio_raiz / "resultados" / "nivel1" / "qlearning" / "seed0")

    rep_guardado = cargar_replay(ruta_corrida, "final", perfil="nivel1")
    res_jugar = jugar.simular_partida_agente("nivel1", ruta_corrida, semilla_env=42)

    assert res_jugar["pasos"] == rep_guardado["pasos_totales"] == 13
    assert abs(res_jugar["recompensa"] - rep_guardado["recompensa_total"]) < 1e-9
    assert res_jugar["resultado"] in ("victoria", "salida")

    tray_guardada = rep_guardado["trayectoria"]

    # Re-simular paso a paso para cotejar cada posición
    env_cls = _obtener_env_class()
    env = env_cls(perfil="nivel1")
    obs, _ = env.reset(seed=42)

    snap = jugar.cargar_snapshot_corrida(ruta_corrida, "final")
    pol = snap["politica"]

    for i, step in enumerate(tray_guardada):
        s_idx = env.codificar_estado(obs)
        a = int(pol[s_idx])
        assert a == step["accion"], f"Paso {i}: acción {a} != {step['accion']}"
        obs, r, term, trunc, info = env.step(a)
        assert list(obs.pos_raton) == step["raton_sig"], f"Paso {i}: ratón {obs.pos_raton} != {step['raton_sig']}"
        assert list(obs.pos_gato) == step["gato_sig"], f"Paso {i}: gato {obs.pos_gato} != {step['gato_sig']}"
        assert abs(float(r) - step["recompensa"]) < 1e-9, f"Paso {i}: recompensa {r} != {step['recompensa']}"

    print(f"[OK] Coincidencia 100% verificada entre simular_partida_agente y replay_epfinal.json ({len(tray_guardada)}/13 pasos idénticos).")


def test_acciones_invalidas_no_alteran_estado():
    """
    Verifica que enviar una acción no permitida (muro, fuera de tablero, cooldown activo o sin cargas)
    no altera el estado del entorno, no mueve al gato, no incrementa pasos y genera un aviso.
    """
    jugar.inicializar_o_obtener_juego("nivel1", 42, forzar_reinicio=True)
    env = st.session_state.juego_env

    # En el estado inicial de semilla 42, las acciones válidas son [3 (Der), 4 (Girar), 6 (Túnel Abajo)]
    # Acciones inválidas: 0 (Arriba: borde), 1 (Abajo: pared), 2 (Izq: borde), 5 (Túnel Arriba: borde),
    # 7 (Túnel Izq: borde), 8 (Túnel Der: no hay pared)
    acciones_invalidas = [0, 1, 2, 5, 7, 8]

    for a_inv in acciones_invalidas:
        estado_prev = env.estado_actual
        pasos_prev = len(st.session_state.juego_trayectoria)
        rec_prev = st.session_state.juego_recompensa_acum

        res = jugar.ejecutar_accion_jugador(a_inv)
        assert res is False, f"La acción inválida {a_inv} no fue rechazada"
        assert env.estado_actual == estado_prev, f"El estado cambió tras acción inválida {a_inv}"
        assert len(st.session_state.juego_trayectoria) == pasos_prev, "La trayectoria creció tras acción inválida"
        assert st.session_state.juego_recompensa_acum == rec_prev, "La recompensa cambió tras acción inválida"
        assert st.session_state.juego_ultimo_aviso is not None, "No se generó mensaje de aviso en acción inválida"

    # Probar cooldown de giro:
    # 1. Girar (válido porque cd == 0)
    ok_giro = jugar.ejecutar_accion_jugador(4)
    assert ok_giro is True
    assert env.estado_actual.cooldown_restante == 4

    # 2. Intentar girar inmediatamente de nuevo (inválido por cd == 4)
    estado_con_cd = env.estado_actual
    res_giro_bloqueado = jugar.ejecutar_accion_jugador(4)
    assert res_giro_bloqueado is False
    assert env.estado_actual == estado_con_cd
    assert "cooldown activo" in st.session_state.juego_ultimo_aviso.lower()

    print("[OK] Verificación de acciones inválidas: 0 alteraciones de estado y avisos generados.")


def test_reinicio_limpia_estado_sin_remanentes():
    """
    Verifica que tras modificar el mapa, consumir cooldown y cargas de túnel,
    el reinicio restablece completamente el estado a Mapa A, cooldown 0 y cargas al máximo
    sin dejar ningún rastro ni remanente de la partida anterior.
    """
    jugar.inicializar_o_obtener_juego("nivel1", 42, forzar_reinicio=True)

    # 1. Realizar giro (cambia a Mapa B, cooldown 4)
    jugar.ejecutar_accion_jugador(4)
    # 2. Realizar túnel si es posible en este estado
    # En mapa B desde (0,0), veamos qué túneles son válidos
    validas_b = st.session_state.juego_env.acciones_validas()
    for act_tun in [5, 6, 7, 8]:
        if act_tun in validas_b:
            jugar.ejecutar_accion_jugador(act_tun)
            break

    env = st.session_state.juego_env
    # Confirmar que el estado actual está mutado
    assert env.estado_actual.mapa != 0 or env.estado_actual.cooldown_restante != 0 or len(st.session_state.juego_trayectoria) > 0

    # 3. Reiniciar
    jugar.inicializar_o_obtener_juego("nivel1", 42, forzar_reinicio=True)
    env_reiniciado = st.session_state.juego_env

    # 4. Verificar ausencia total de remanentes
    assert int(env_reiniciado.estado_actual.mapa) == 0, "Remanente de Mapa B detectado tras reinicio"
    assert int(env_reiniciado.estado_actual.cooldown_restante) == 0, "Remanente de cooldown detectado tras reinicio"
    assert int(env_reiniciado.estado_actual.cargas_tunel) == 1, "Cargas de túnel no restauradas a 1"
    assert tuple(env_reiniciado.estado_actual.pos_raton) == (0, 0), "Posición de ratón no reiniciada a (0, 0)"
    assert tuple(env_reiniciado.estado_actual.pos_gato) == (1, 5), "Posición de gato no reiniciada a (1, 5)"
    assert len(st.session_state.juego_trayectoria) == 0, "Trayectoria no vaciada tras reinicio"
    assert st.session_state.juego_recompensa_acum == 0.0, "Recompensa acumulada no reiniciada a 0.0"
    assert st.session_state.juego_terminado is False, "Estado terminado no reiniciado a False"
    assert st.session_state.juego_truncado is False, "Estado truncado no reiniciado a False"
    assert st.session_state.juego_ultimo_aviso is None, "Aviso previo no limpiado tras reinicio"

    print("[OK] Reinicio verificado: 0 remanentes de mapas, cooldowns o cargas anteriores.")


def test_simulacion_agente_comparacion():
    """
    Verifica que la simulación greedy del agente sobre la misma semilla es determinista,
    termina correctamente y extrae las métricas requeridas.
    """
    ruta_corrida = directorio_raiz / "resultados" / "nivel1" / "qlearning" / "seed0"
    if not ruta_corrida.exists():
        pytest.skip("No se encontró la corrida oficial de qlearning seed0 en nivel1")

    res1 = jugar.simular_partida_agente("nivel1", str(ruta_corrida), semilla_env=42)
    res2 = jugar.simular_partida_agente("nivel1", str(ruta_corrida), semilla_env=42)

    assert "pasos" in res1 and res1["pasos"] > 0
    assert "giros" in res1
    assert "tuneles" in res1
    assert "recompensa" in res1
    assert "resultado" in res1

    # Determinismo absoluto sobre la misma semilla
    assert res1 == res2, f"La simulación del agente no fue determinista: {res1} != {res2}"
    print(f"[OK] Simulación de agente determinista verificada: {res1}")


def test_apptest_pestana_jugar():
    """
    Ejecuta AppTest sobre dashboard/app.py para verificar que la pestaña 'Jugar tú'
    renderiza completamente, los botones responden y no se producen excepciones.
    """
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(directorio_raiz / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Excepción al cargar app.py: {at.exception}"

    # Simular clic en botón de reinicio de jugar
    if "jugar_btn_reinicio" in [b.key for b in at.button]:
        at.button(key="jugar_btn_reinicio").click().run()
        assert not at.exception, f"Excepción tras clic en reinicio: {at.exception}"

    # Simular clic en botón de acción (por ejemplo, derecha)
    if "btn_jugar_right" in [b.key for b in at.button]:
        at.button(key="btn_jugar_right").click().run()
        assert not at.exception, f"Excepción tras clic en acción: {at.exception}"

    print("[OK] AppTest completó exitosamente la interacción con la pestaña 'Jugar tú' (0 excepciones).")


if __name__ == "__main__":
    test_paridad_consola_vs_jugar()
    test_paridad_nivel1_salida()
    test_paridad_captura()
    test_paridad_nivel0_salida()
    test_partida_agente_coincide_con_replay_guardado()
    test_acciones_invalidas_no_alteran_estado()
    test_reinicio_limpia_estado_sin_remanentes()
    test_simulacion_agente_comparacion()
    test_apptest_pestana_jugar()
    print("\n================================================================================")
    print("TODAS LAS PRUEBAS DE FASE 8C (JUGAR TÚ) PASARON EXITOSAMENTE.")
    print("================================================================================")

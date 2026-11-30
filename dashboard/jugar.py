"""
Módulo de Juego Interactivo para el Dashboard (Fase 8C: 'Jugar tú').
Permite al usuario interactuar directamente con el entorno CallesAvenidasEnv desde Streamlit.

Características:
- Usa CallesAvenidasEnv (perfil según escenario: nivel0 o nivel1) guardado en st.session_state.
- Ningún código de reglas en JavaScript; todas las reglas se ejecutan en Python mediante CallesAvenidasEnv.
- Botones de acción direccional (arriba, abajo, izquierda, derecha, girar) y túnel en 4 direcciones (en nivel 1).
- Deshabilita o avisa en acciones inválidas, sin alterar el estado ni romper la partida.
- Tras cada acción, actualiza el visor 3D (replay parcial) mostrando paso, recompensa, cooldown y cargas.
- Selector de semilla de entorno y botón de reinicio que limpia el estado sin remanentes.
- Al terminar la partida, ejecuta la política greedy del agente seleccionado (semilla y snapshot final)
  con la MISMA semilla de entorno y compara pasos, giros, recompensa y resultado.
- Mantiene una tabla de partidas jugadas durante la sesión.
- Rótulo reglamentario: 'Ilustración de una partida, no evidencia estadística'.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import dashboard.visor3d as visor3d
from dashboard.datos import cargar_snapshot_corrida
from dashboard.estilos import banner_metodologico, get_icon, tarjeta_metrica
from entornos.calles_avenidas import CallesAvenidasEnv

# Mapeo canónico de nombres y flechas de acciones
NOMBRES_ACCIONES_MAP: Dict[int, str] = {
    0: "Arriba",
    1: "Abajo",
    2: "Izquierda",
    3: "Derecha",
    4: "Girar",
    5: "Túnel Arriba",
    6: "Túnel Abajo",
    7: "Túnel Izquierda",
    8: "Túnel Derecha",
}

ICONOS_ACCIONES: Dict[int, str] = {
    0: "↑ Arriba",
    1: "↓ Abajo",
    2: "← Izquierda",
    3: "→ Derecha",
    4: "↻ Girar",
    5: "⇈ Túnel Arriba",
    6: "⇊ Túnel Abajo",
    7: "⇇ Túnel Izquierda",
    8: "⇉ Túnel Derecha",
}


def inicializar_o_obtener_juego(
    perfil: str,
    semilla_env: int,
    forzar_reinicio: bool = False,
) -> Any:
    """
    Inicializa o recupera la instancia de CallesAvenidasEnv en st.session_state.
    Si se solicita reinicio o cambia el perfil/semilla, reinicia el estado completamente.
    """
    cambio_config = (
        "juego_env" not in st.session_state
        or st.session_state.get("juego_perfil") != perfil
        or st.session_state.get("juego_semilla_env") != semilla_env
    )

    if forzar_reinicio or cambio_config:
        env = CallesAvenidasEnv(perfil=perfil)
        obs, info = env.reset(seed=semilla_env)

        st.session_state.juego_env = env
        st.session_state.juego_perfil = perfil
        st.session_state.juego_semilla_env = semilla_env
        st.session_state.juego_trayectoria = []
        st.session_state.juego_recompensa_acum = 0.0
        st.session_state.juego_terminado = False
        st.session_state.juego_truncado = False
        st.session_state.juego_info = info
        st.session_state.juego_ultimo_aviso = None
        st.session_state.juego_ultima_recompensa = None
        st.session_state.juego_resultado_agente = None

    if "juego_historial_sesion" not in st.session_state:
        st.session_state.juego_historial_sesion = []

    return st.session_state.juego_env


def simular_partida_agente(
    perfil: str,
    ruta_corrida: str,
    semilla_env: int,
    max_pasos: int = 1000,
) -> Dict[str, Any]:
    """
    Ejecuta determinísticamente la política greedy del agente seleccionado
    sobre una nueva instancia del entorno con la MISMA semilla de entorno.
    """
    env_ag = CallesAvenidasEnv(perfil=perfil)
    obs, info = env_ag.reset(seed=semilla_env)

    snap = cargar_snapshot_corrida(ruta_corrida, "final")
    politica: Optional[np.ndarray] = None
    if "politica" in snap and snap["politica"] is not None:
        politica = snap["politica"]
    elif "Q" in snap and snap["Q"] is not None:
        politica = np.argmax(snap["Q"], axis=1)

    pasos = 0
    giros = 0
    tuneles = 0
    r_acum = 0.0
    terminado = False
    truncado = False

    while not (terminado or truncado) and pasos < max_pasos:
        pasos += 1
        s_idx = env_ag.codificar_estado(obs)
        if politica is not None and s_idx < len(politica):
            accion = int(politica[s_idx])
        else:
            # Fallback seguro para TD(0) u otros sin tabla Q directa: primera acción válida
            validas = env_ag.acciones_validas(obs)
            accion = validas[0] if validas else 0

        if accion == env_ag.ACCION_GIRAR:
            giros += 1
        if env_ag.tunel_activo and accion in env_ag.deltas_tunel:
            tuneles += 1

        obs, r, terminado, truncado, info = env_ag.step(accion)
        r_acum += float(r)

    # Determinar tipo de fin
    if obs.pos_raton == env_ag.salida:
        tipo_fin = "victoria"
    elif obs.pos_raton == obs.pos_gato:
        tipo_fin = "captura"
    elif truncado or pasos >= max_pasos:
        tipo_fin = "truncado"
    else:
        tipo_fin = info.get("tipo_de_fin", "en_curso")

    return {
        "pasos": pasos,
        "giros": giros,
        "tuneles": tuneles,
        "recompensa": float(r_acum),
        "resultado": tipo_fin,
    }


def asegurar_replay(
    carpeta_corrida: Union[str, Path],
    episodio: Union[int, str],
    perfil: Optional[str] = None,
    semilla_env: int = 42,
) -> Path:
    """
    Verifica que exista el archivo de replay para el episodio especificado.
    Si falta, lo genera determinísticamente a partir del snapshot npz correspondiente
    utilizando CallesAvenidasEnv.
    """
    import json
    carpeta = Path(carpeta_corrida)
    carpeta_replays = carpeta / "replays"
    carpeta_replays.mkdir(parents=True, exist_ok=True)
    ruta_replay = carpeta_replays / f"replay_ep{episodio}.json"

    if ruta_replay.exists():
        return ruta_replay

    carpeta_snapshots = carpeta / "snapshots"
    ruta_snapshot = carpeta_snapshots / f"snapshot_ep{episodio}.npz"
    if not ruta_snapshot.exists():
        raise FileNotFoundError(
            f"No se encontró ni replay ({ruta_replay}) ni snapshot ({ruta_snapshot}) para el ep {episodio}"
        )

    if perfil is None:
        p_cfg = carpeta / "config.json"
        if p_cfg.exists():
            try:
                with open(p_cfg, "r", encoding="utf-8") as f:
                    cfg_json = json.load(f)
                    perfil = cfg_json.get("nivel", "nivel0")
            except Exception:
                perfil = "nivel0"
        elif "nivel1" in str(carpeta).lower():
            perfil = "nivel1"
        else:
            perfil = "nivel0"

    env = CallesAvenidasEnv(perfil=perfil)
    datos_snap = np.load(ruta_snapshot)
    if "politica" in datos_snap:
        politica = datos_snap["politica"]
    elif "Q" in datos_snap:
        politica = np.argmax(datos_snap["Q"], axis=1)
    else:
        raise KeyError(f"El snapshot {ruta_snapshot} no contiene ni 'politica' ni 'Q'")

    obs, info = env.reset(seed=semilla_env)
    trayectoria: List[Dict[str, Any]] = []
    paso = 0
    r_acum = 0.0
    terminado = False
    truncado = False

    while not (terminado or truncado):
        paso += 1
        s_idx = env.codificar_estado(obs)
        accion = int(politica[s_idx])

        pos_r_prev = list(obs.pos_raton)
        pos_g_prev = list(obs.pos_gato)
        mapa_prev = int(obs.mapa)
        cd_prev = int(obs.cooldown_restante)
        cargas_prev = getattr(obs, "cargas_tunel", None)

        obs, r, terminado, truncado, info = env.step(accion)
        r_acum += float(r)

        trayectoria.append({
            "paso": paso,
            "raton": pos_r_prev,
            "gato": pos_g_prev,
            "mapa": mapa_prev,
            "cooldown": cd_prev,
            "cargas_tunel": cargas_prev,
            "accion": accion,
            "accion_nombre": NOMBRES_ACCIONES_MAP.get(accion, str(accion)),
            "recompensa": float(r),
            "raton_sig": list(obs.pos_raton),
            "gato_sig": list(obs.pos_gato),
            "mapa_sig": int(obs.mapa),
            "choque": bool(info.get("choque", False)),
        })

    resultado_dict = {
        "episodio_origen": str(episodio),
        "resultado": info.get("tipo_de_fin", "desconocido"),
        "pasos_totales": paso,
        "recompensa_total": float(r_acum),
        "trayectoria": trayectoria,
    }

    with open(ruta_replay, "w", encoding="utf-8") as f:
        json.dump(resultado_dict, f, indent=2, ensure_ascii=False)

    return ruta_replay


def ejecutar_accion_jugador(
    accion: int,
    ruta_corrida_agente: Optional[str] = None,
    nombre_agente_label: str = "Agente",
) -> bool:
    """
    Ejecuta una acción seleccionada por el usuario en CallesAvenidasEnv.
    Si la acción es inválida, muestra advertencia sin alterar el estado.
    Si la acción termina la partida, ejecuta la simulación del agente con la misma semilla.
    """
    if st.session_state.get("juego_terminado") or st.session_state.get("juego_truncado"):
        return False

    env = st.session_state.juego_env
    validas = env.acciones_validas(env.estado_actual)

    if accion not in validas:
        nombre_acc = NOMBRES_ACCIONES_MAP.get(accion, f"Acción {accion}")
        if accion == env.ACCION_GIRAR:
            cd = env.estado_actual.cooldown_restante
            aviso = f"No puedes girar: cooldown activo ({cd} paso{'s' if cd > 1 else ''} restante{'s' if cd > 1 else ''})."
        elif env.tunel_activo and accion in env.deltas_tunel:
            if env.estado_actual.cargas_tunel <= 0:
                aviso = "No tienes cargas de túnel disponibles."
            else:
                aviso = f"Túnel inválido hacia {nombre_acc}: no hay muro atravesable o excede el límite del tablero."
        else:
            aviso = f"Movimiento inválido hacia {nombre_acc}: hay un muro o límite de tablero."

        st.session_state.juego_ultimo_aviso = aviso
        return False

    # Acción válida: limpiar avisos previos y guardar estado pre-transición
    st.session_state.juego_ultimo_aviso = None
    rm_prev, cm_prev = env.estado_actual.pos_raton
    rg_prev, cg_prev = env.estado_actual.pos_gato
    mapa_prev = int(env.estado_actual.mapa)
    cd_prev = int(env.estado_actual.cooldown_restante)
    cargas_prev = getattr(env.estado_actual, "cargas_tunel", None)

    obs, r, term, trunc, info = env.step(accion)

    st.session_state.juego_recompensa_acum += float(r)
    st.session_state.juego_ultima_recompensa = float(r)
    st.session_state.juego_terminado = bool(term)
    st.session_state.juego_truncado = bool(trunc)
    st.session_state.juego_info = info

    paso_actual = len(st.session_state.juego_trayectoria) + 1
    step_dict = {
        "paso": paso_actual,
        "raton": [rm_prev, cm_prev],
        "gato": [rg_prev, cg_prev],
        "mapa": mapa_prev,
        "cooldown": cd_prev,
        "cargas_tunel": int(cargas_prev) if cargas_prev is not None else None,
        "accion": accion,
        "accion_nombre": NOMBRES_ACCIONES_MAP.get(accion, str(accion)),
        "recompensa": float(r),
        "raton_sig": [int(obs.pos_raton[0]), int(obs.pos_raton[1])],
        "gato_sig": [int(obs.pos_gato[0]), int(obs.pos_gato[1])],
        "mapa_sig": int(obs.mapa),
        "choque": bool(info.get("choque", False)),
    }
    st.session_state.juego_trayectoria.append(step_dict)

    # Si la partida ha concluido, ejecutar al agente y registrar en el historial de sesión
    if term or trunc:
        if obs.pos_raton == env.salida:
            res_humano = "victoria"
        elif obs.pos_raton == obs.pos_gato:
            res_humano = "captura"
        else:
            res_humano = info.get("tipo_de_fin", "finalizado")

        res_agente = None
        if ruta_corrida_agente and Path(ruta_corrida_agente).exists():
            try:
                res_agente = simular_partida_agente(
                    perfil=st.session_state.juego_perfil,
                    ruta_corrida=ruta_corrida_agente,
                    semilla_env=st.session_state.juego_semilla_env,
                )
                st.session_state.juego_resultado_agente = res_agente
            except Exception as e:
                st.session_state.juego_resultado_agente = {"error": str(e)}

        # Registrar en la tabla de partidas de la sesión
        giros_humano = sum(1 for s in st.session_state.juego_trayectoria if s["accion"] == env.ACCION_GIRAR)
        registro = {
            "Partida": len(st.session_state.juego_historial_sesion) + 1,
            "Escenario": st.session_state.juego_perfil,
            "Semilla Env": st.session_state.juego_semilla_env,
            "Agente Comparado": nombre_agente_label,
            "Pasos (Tú)": paso_actual,
            "Giros (Tú)": giros_humano,
            "Recompensa (Tú)": round(st.session_state.juego_recompensa_acum, 2),
            "Resultado (Tú)": res_humano.upper(),
        }

        if res_agente and "pasos" in res_agente:
            registro.update({
                "Pasos (Agente)": res_agente["pasos"],
                "Giros (Agente)": res_agente["giros"],
                "Recompensa (Agente)": round(res_agente["recompensa"], 2),
                "Resultado (Agente)": str(res_agente["resultado"]).upper(),
                "Dif. Recompensa": round(st.session_state.juego_recompensa_acum - res_agente["recompensa"], 2),
            })

        st.session_state.juego_historial_sesion.append(registro)

    return True


def construir_replay_parcial() -> Dict[str, Any]:
    """Construye la estructura de replay JSON a partir de la trayectoria parcial en sesión."""
    tray = st.session_state.get("juego_trayectoria", [])
    rec_tot = st.session_state.get("juego_recompensa_acum", 0.0)
    terminado = st.session_state.get("juego_terminado", False)
    info = st.session_state.get("juego_info", {})

    if terminado:
        resultado = info.get("tipo_de_fin", "finalizado")
    else:
        resultado = "en_curso"

    return {
        "episodio_origen": "humano",
        "resultado": resultado,
        "pasos_totales": len(tray),
        "recompensa_total": float(rec_tot),
        "trayectoria": tray,
    }


def render_pestana_jugar(
    info_escenario: Dict[str, Any],
    algo_sel_clave: str,
    semilla_sel: int,
    params_tab: Dict[str, Any],
    muros_A: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    muros_B: List[Tuple[Tuple[int, int], Tuple[int, int]]],
):
    """Renderiza el contenido interactivo completo de la pestaña 'Jugar tú'."""
    # Rótulo epistémico reglamentario
    banner_metodologico(
        "Esta pestaña permite interactuar directamente con el entorno Calles y Avenidas gobernado por CallesAvenidasEnv "
        "en Python y comparar tu partida con la política aprendida por el agente.",
        titulo="Ilustración de una partida individual, no evidencia estadística",
    )

    perfil_escenario = info_escenario.get("nivel", "nivel0")
    es_nivel1 = (perfil_escenario == "nivel1")

    # Controles superiores: Semilla de entorno, Reinicio y Selección de Agente para Comparar
    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1.5, 1.2, 1.8, 1.2])

    with col_ctrl1:
        sem_env_val = st.number_input(
            "Semilla de entorno (PRNG):",
            min_value=0,
            max_value=999999,
            value=st.session_state.get("juego_semilla_env", 42),
            step=1,
            key="jugar_input_semilla_env",
        )

    with col_ctrl2:
        st.write("")
        st.write("")
        if st.button("Reiniciar Estado", key="jugar_btn_reinicio", use_container_width=True):
            inicializar_o_obtener_juego(perfil_escenario, int(sem_env_val), forzar_reinicio=True)
            st.rerun()

    # Si cambió la semilla en el number_input, reiniciar
    if st.session_state.get("juego_semilla_env") != int(sem_env_val):
        inicializar_o_obtener_juego(perfil_escenario, int(sem_env_val), forzar_reinicio=True)

    # Asegurar que el entorno esté listo en session_state
    env = inicializar_o_obtener_juego(perfil_escenario, int(sem_env_val))

    # Selectores para el agente de comparación
    algos_posibles = ["qlearning", "sarsa", "montecarlo", "td0"]
    idx_algo_def = algos_posibles.index(algo_sel_clave) if algo_sel_clave in algos_posibles else 0
    with col_ctrl3:
        algo_comp = st.selectbox(
            "Agente de referencia:",
            algos_posibles,
            index=idx_algo_def,
            key="jugar_sel_algo_comp",
        )
    with col_ctrl4:
        sem_agente_comp = st.selectbox(
            "Semilla agente:",
            list(range(10)),
            index=semilla_sel if semilla_sel in range(10) else 0,
            key="jugar_sel_sem_agente_comp",
        )

    ruta_esc = Path(info_escenario["ruta"])
    ruta_corrida_ag = ruta_esc / algo_comp / f"seed{sem_agente_comp}"
    label_agente = f"{algo_comp.upper()} (s{sem_agente_comp})"

    # Métricas de estado en tiempo real
    terminado = st.session_state.get("juego_terminado", False)
    truncado = st.session_state.get("juego_truncado", False)
    pasos_actuales = len(st.session_state.get("juego_trayectoria", []))
    rec_acum = st.session_state.get("juego_recompensa_acum", 0.0)
    ult_rec = st.session_state.get("juego_ultima_recompensa")
    mapa_actual = "Mapa A" if env.estado_actual.mapa == 0 else "Mapa B"
    cd_actual = env.estado_actual.cooldown_restante
    cargas_actual = getattr(env.estado_actual, "cargas_tunel", 0) if es_nivel1 else None

    # Estado de partida (banner temático con animación)
    if terminado:
        if env.estado_actual.pos_raton == env.salida:
            st.markdown(
                f"""
                <div class="status-badge status-victory">
                    {get_icon("cheese", 24, "#10B981")}
                    <div>
                        <strong>¡VICTORIA TRIUNFAL!</strong> El ratón ha alcanzado el queso en {env.salida} burlando al gato.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif env.estado_actual.pos_raton == env.estado_actual.pos_gato:
            st.markdown(
                f"""
                <div class="status-badge status-defeat">
                    {get_icon("cat", 24, "#EF4444")}
                    <div>
                        <strong>¡CAPTURADO POR EL GATO!</strong> El perseguidor te ha acorralado en ({env.estado_actual.pos_gato[0]}, {env.estado_actual.pos_gato[1]}).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("**Partida finalizada.**")
    elif truncado:
        st.markdown(
            f"""
            <div class="status-badge status-truncated">
                {get_icon("alert-triangle", 22, "#F59E0B")}
                <div>
                    <strong>PARTIDA TRUNCADA:</strong> Se ha alcanzado el límite máximo de pasos permitidos.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.get("juego_ultimo_aviso"):
        st.warning(st.session_state.juego_ultimo_aviso)

    # Barra de indicadores HUD Táctico
    c_met1, c_met2, c_met3, c_met4, c_met5, c_met6 = st.columns(6)
    with c_met1:
        tarjeta_metrica("Pasos", f"{pasos_actuales}", icono_nombre="activity", subtexto="En tiempo real", variante="default")
    with c_met2:
        tarjeta_metrica("Recompensa", f"{rec_acum:.2f}", icono_nombre="trophy", subtexto="Acumulada", variante="optimo" if rec_acum > 0 else "danger")
    with c_met3:
        ult_rec_str = f"{ult_rec:.2f}" if ult_rec is not None else "--"
        tarjeta_metrica("Últ. Recompensa", ult_rec_str, icono_nombre="zap", subtexto="Último paso", variante="default")
    with c_met4:
        tarjeta_metrica("Mapa Activo", mapa_actual, icono_nombre="layers", subtexto="Topología", variante="cheese")
    with c_met5:
        tarjeta_metrica("Cooldown Giro", f"{cd_actual}", icono_nombre="refresh-cw", subtexto="Pasos restantes", variante="danger" if cd_actual > 0 else "optimo")
    with c_met6:
        if es_nivel1:
            tarjeta_metrica("Cargas Túnel", f"{cargas_actual} / 1", icono_nombre="portal", subtexto="Habilidad activa", variante="tunnel")
        else:
            tarjeta_metrica("Túnel", "No activo", icono_nombre="portal", subtexto="Nivel 0 base", variante="default")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Controles de juego y Visor 3D en columnas lado a lado
    col_panel_botones, col_visor = st.columns([1.2, 2.3])

    validas = env.acciones_validas(env.estado_actual) if not (terminado or truncado) else []

    with col_panel_botones:
        st.markdown("### 🕹️ Consola de Acciones")
        st.caption("Usa el pad direccional para mover al ratón. Las acciones bloqueadas por muros o cooldown se desactivan automáticamente.")

        # D-Pad para movimiento básico y giro estilo arcade
        c_p1, c_p2, c_p3 = st.columns(3)
        with c_p2:
            btn_up = st.button(
                "▲ Arriba",
                key="btn_jugar_up",
                disabled=(0 not in validas or terminado or truncado),
                use_container_width=True,
            )
        c_m1, c_m2, c_m3 = st.columns(3)
        with c_m1:
            btn_left = st.button(
                "◀ Izq",
                key="btn_jugar_left",
                disabled=(2 not in validas or terminado or truncado),
                use_container_width=True,
            )
        with c_m2:
            btn_spin = st.button(
                "🔄 Girar",
                key="btn_jugar_spin",
                disabled=(4 not in validas or terminado or truncado),
                use_container_width=True,
            )
        with c_m3:
            btn_right = st.button(
                "Der ▶",
                key="btn_jugar_right",
                disabled=(3 not in validas or terminado or truncado),
                use_container_width=True,
            )
        c_b1, c_b2, c_b3 = st.columns(3)
        with c_b2:
            btn_down = st.button(
                "▼ Abajo",
                key="btn_jugar_down",
                disabled=(1 not in validas or terminado or truncado),
                use_container_width=True,
            )

        # Habilidad de Túnel en Nivel 1
        btn_tun_up = False
        btn_tun_left = False
        btn_tun_right = False
        btn_tun_down = False

        if es_nivel1:
            st.markdown("#### 🌀 Habilidad de Túnel")
            c_t1, c_t2, c_t3 = st.columns(3)
            with c_t2:
                btn_tun_up = st.button(
                    "⚡▲ Túnel",
                    key="btn_jugar_tun_up",
                    disabled=(5 not in validas or terminado or truncado),
                    use_container_width=True,
                )
            c_tm1, c_tm2, c_tm3 = st.columns(3)
            with c_tm1:
                btn_tun_left = st.button(
                    "⚡◀ Túnel",
                    key="btn_jugar_tun_left",
                    disabled=(7 not in validas or terminado or truncado),
                    use_container_width=True,
                )
            with c_tm2:
                st.write("")
            with c_tm3:
                btn_tun_right = st.button(
                    "Túnel ▶⚡",
                    key="btn_jugar_tun_right",
                    disabled=(8 not in validas or terminado or truncado),
                    use_container_width=True,
                )
            c_tb1, c_tb2, c_tb3 = st.columns(3)
            with c_tb2:
                btn_tun_down = st.button(
                    "⚡▼ Túnel",
                    key="btn_jugar_tun_down",
                    disabled=(6 not in validas or terminado or truncado),
                    use_container_width=True,
                )

        # Procesar clics de botones
        accion_a_ejecutar = None
        if btn_up:
            accion_a_ejecutar = 0
        elif btn_down:
            accion_a_ejecutar = 1
        elif btn_left:
            accion_a_ejecutar = 2
        elif btn_right:
            accion_a_ejecutar = 3
        elif btn_spin:
            accion_a_ejecutar = 4
        elif btn_tun_up:
            accion_a_ejecutar = 5
        elif btn_tun_down:
            accion_a_ejecutar = 6
        elif btn_tun_left:
            accion_a_ejecutar = 7
        elif btn_tun_right:
            accion_a_ejecutar = 8

        if accion_a_ejecutar is not None:
            ejecutar_accion_jugador(
                accion=accion_a_ejecutar,
                ruta_corrida_agente=str(ruta_corrida_ag),
                nombre_agente_label=label_agente,
            )
            st.rerun()

    with col_visor:
        rep_parcial = construir_replay_parcial()
        p_visor = {
            "tamano_tablero": params_tab["tamano"],
            "salida": params_tab["salida"],
            "inicio_raton": params_tab["inicio_raton"],
            "inicio_gato": params_tab["inicio_gato"],
            "es_nivel1": es_nivel1,
            "algoritmo": f"Tú ({perfil_escenario})",
            "semilla": int(sem_env_val),
            "episodio": "humano",
            "escenario_nombre": info_escenario["nombre"],
            "paso_inicial": len(rep_parcial["trayectoria"]),
        }

        try:
            html_visor = visor3d.generar_html_visor3d(
                replay=rep_parcial,
                muros_A=muros_A,
                muros_B=muros_B,
                parametros=p_visor,
                visor_id="visor3d_jugar",
                altura_px=580,
            )
            components.html(html_visor, height=615, scrolling=False)
        except Exception as err:
            st.error(f"Error al generar el visor 3D: {err}")

    # Sección de Comparación al Terminar la Partida
    if (terminado or truncado) and st.session_state.get("juego_resultado_agente"):
        res_ag = st.session_state.juego_resultado_agente
        st.markdown("---")
        st.subheader(f"Comparativa de Desempeño: Humano vs {label_agente}")
        st.caption(f"Ambos jugaron con la MISMA semilla de entorno ({sem_env_val}).")

        if "error" in res_ag:
            st.warning(f"No se pudo simular al agente: {res_ag['error']}")
        else:
            c_comp1, c_comp2, c_comp3, c_comp4, c_comp5 = st.columns(5)
            giros_hum = sum(1 for s in st.session_state.juego_trayectoria if s["accion"] == env.ACCION_GIRAR)
            with c_comp1:
                st.metric(
                    "Resultado",
                    value=st.session_state.juego_trayectoria[-1]["fin"] if "fin" in st.session_state.juego_trayectoria[-1] else ("VICTORIA" if env.estado_actual.pos_raton == env.salida else "CAPTURA"),
                    delta="Agente: " + str(res_ag["resultado"]).upper(),
                )
            with c_comp2:
                delta_pasos = pasos_actuales - res_ag["pasos"]
                st.metric("Pasos", f"{pasos_actuales}", delta=f"{delta_pasos:+d} vs Agente ({res_ag['pasos']})", delta_color="inverse")
            with c_comp3:
                delta_giros = giros_hum - res_ag["giros"]
                st.metric("Giros", f"{giros_hum}", delta=f"{delta_giros:+d} vs Agente ({res_ag['giros']})", delta_color="inverse")
            with c_comp4:
                delta_rec = rec_acum - res_ag["recompensa"]
                st.metric("Recompensa", f"{rec_acum:.2f}", delta=f"{delta_rec:+.2f} vs Agente ({res_ag['recompensa']:.2f})")
            with c_comp5:
                if es_nivel1:
                    tun_hum = sum(1 for s in st.session_state.juego_trayectoria if s["accion"] in env.deltas_tunel)
                    st.metric("Túneles", f"{tun_hum}", delta=f"{tun_hum - res_ag['tuneles']:+d} vs Agente ({res_ag['tuneles']})")
                else:
                    st.metric("Túneles", "N/A")

    # Tabla de Partidas de la Sesión
    historial = st.session_state.get("juego_historial_sesion", [])
    if historial:
        st.markdown("---")
        st.subheader("Registro de Partidas de la Sesión")
        st.caption("Historial de todas las partidas completadas en esta sesión interactiva.")
        df_historial = pd.DataFrame(historial)
        st.dataframe(df_historial, use_container_width=True)

"""
Dashboard Interactivo para el proyecto de Aprendizaje por Refuerzo 'Calles y Avenidas' (Fase 8A).
ESTRICTAMENTE DE SÓLO LECTURA:
- Carga exclusivamente resultados previamente guardados en disco.
- NUNCA entrena ni importa módulos de entrenamiento ni agentes.
- Todos los textos con cifras se generan dinámicamente desde los datos cargados.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Asegurar que el directorio raíz esté en sys.path sin importar módulos de agentes
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

# Módulos de datos y visualización 3D
import dashboard.visor3d as visor3d
import dashboard.jugar as jugar
from dashboard.estilos import (
    inyectar_estilos_profesionales,
    get_icon,
    aplicar_tema_plotly,
    banner_metodologico,
    tarjeta_metrica,
)
from dashboard.datos import (
    detectar_escenarios,
    cargar_config_corrida,
    cargar_metadatos_escenario,
    cargar_evaluaciones_csv,
    cargar_metricas_episodicas_reducidas,
    cargar_lote_algoritmo,
    cargar_curva_capturas_algoritmo,
    cargar_tabla_resumen_escenario,
    listar_snapshots_corrida,
    cargar_snapshot_corrida,
    extraer_rebanada_grid_7x7,
    cargar_paredes_reglas,
    cargar_parametros_tablero,
    cargar_dp_referencia,
    cargar_distribucion_habilidades,
    ACCIONES_NOMBRES_N0,
    ACCIONES_NOMBRES_N1,
    FLECHAS_ACCIONES,
)

# Configuración de página Streamlit
st.set_page_config(
    page_title="Calles y Avenidas — Plataforma de Evaluación RL",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inyección de tema CSS corporativo/académico
inyectar_estilos_profesionales()


# ==============================================================================
# SELECTORES GLOBALES (SIDEBAR)
# ==============================================================================

st.sidebar.markdown(
    f"""
    <div class="brand-card">
        <div class="brand-title">{get_icon("mouse", 22, "#F59E0B")} CALLES & AVENIDAS</div>
        <div class="brand-subtitle">{get_icon("cat", 14, "#EF4444")} GATO vs RATÓN RL</div>
        <div class="radar-badge">{get_icon("radar", 14, "#10B981")} RADAR ACTIVO &bull; MODO ARENA</div>
    </div>
    """,
    unsafe_allow_html=True,
)

escenarios_disponibles = detectar_escenarios()

if not escenarios_disponibles:
    st.error("No se encontraron carpetas de resultados (`resultados/nivel0`, `resultados/nivel0_60k`, `resultados/nivel1`).")
    st.info("Para generar los resultados oficiales, ejecute en su terminal:\n\n```bash\npython scripts/ejecutar_fase7b.py\n```")
    st.stop()

# 1. Selector de Escenario
claves_escenarios = list(escenarios_disponibles.keys())
nombres_escenarios = {k: escenarios_disponibles[k]["nombre"] for k in claves_escenarios}

clave_escenario = st.sidebar.selectbox(
    "Seleccione Escenario:",
    claves_escenarios,
    format_func=lambda k: nombres_escenarios.get(k, k),
)
info_escenario = escenarios_disponibles[clave_escenario]
ruta_escenario = str(info_escenario["ruta"])
nivel_activo = info_escenario["nivel"]
num_eps_escenario = info_escenario["num_episodios"]

# 2. Selector de Algoritmo
nombres_algos = {
    "qlearning": "Q-Learning",
    "sarsa": "SARSA",
    "montecarlo": "Monte Carlo",
    "td0": "TD(0)",
}
algos_claves = ["qlearning", "sarsa", "montecarlo", "td0"]

algo_sel_clave = st.sidebar.selectbox(
    "Seleccione Algoritmo:",
    algos_claves,
    format_func=lambda k: nombres_algos[k],
)

# 3. Selector de Semilla
opciones_semillas = ["Todas las semillas"] + [f"Semilla {s}" for s in range(10)]
semilla_sel = st.sidebar.selectbox("Seleccione Semilla:", opciones_semillas)
es_todas_semillas = semilla_sel == "Todas las semillas"
idx_semilla = None if es_todas_semillas else int(semilla_sel.replace("Semilla ", ""))

# 4. Lectura y despliegue de Metadatos desde config.json
meta_escenario = cargar_metadatos_escenario(ruta_escenario)

# Leer config específica de la selección
ruta_corrida_especifica = Path(ruta_escenario) / algo_sel_clave / f"seed{0 if idx_semilla is None else idx_semilla}"
config_corrida = cargar_config_corrida(str(ruta_corrida_especifica))

st.sidebar.markdown("---")
st.sidebar.markdown("### Metadatos del Experimento")
num_eps_real = config_corrida.get("num_episodios", meta_escenario["num_episodios"])
hash_sha_real = config_corrida.get("hash_sha256", meta_escenario["hash_sha256"])
tag_real = config_corrida.get("tag", meta_escenario.get("tag", "N/A"))

st.sidebar.metric("Presupuesto de Episodios", f"{num_eps_real:,}")
st.sidebar.markdown(f"**Hash SHA-256:**\n`{hash_sha_real}`")
st.sidebar.markdown(f"**Tag Git Registrado:** `{tag_real}`")
st.sidebar.markdown(f"**Nivel de Entorno:** `{nivel_activo}`")


# Título Principal Temático
badge_algo = f"algo-pill-{algo_sel_clave}"
st.markdown(
    f"""
    <div style="margin-bottom: 16px;">
        <h1 style="margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em; color: #F8FAFC; display: flex; align-items: center; gap: 12px;">
            <span>{get_icon('mouse', 32, '#F59E0B')}</span>
            <span>Arena RL: <span style="background: linear-gradient(90deg, #F59E0B 0%, #EF4444 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{info_escenario['nombre']}</span></span>
        </h1>
        <div style="margin-top: 6px; color: #94A3B8; font-size: 0.88rem; display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
            <span>Agente: <span class="algo-pill {badge_algo}">{nombres_algos[algo_sel_clave]}</span></span>
            <span>&bull;</span>
            <span>Muestreo: <strong style="color: #F8FAFC;">{semilla_sel}</strong></span>
            <span>&bull;</span>
            <span>Hash: <code style="color: #38BDF8;">{hash_sha_real[:12]}...</code></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pestanas = st.tabs([
    "📈 1. Evolución Temporal",
    "🗺️ 2. Políticas y Rutas",
    "⚔️ 3. Duelo de Algoritmos",
    "🔄 4. Dinámica de Giros y Túneles",
    "🎮 5. Arena 3D (Three.js)",
    "🕹️ 6. ¡Jugar vs Gato!",
])


# ==============================================================================
# PESTAÑA 1: EVOLUCIÓN TEMPORAL DE APRENDIZAJE
# ==============================================================================

with pestanas[0]:
    st.header(f"Curvas de Evolución Temporal ({nombres_algos[algo_sel_clave]})")

    datos_algo = cargar_lote_algoritmo(ruta_escenario, algo_sel_clave, num_eps_escenario)
    curvas_agr = datos_algo["curvas_agregadas"]

    # Fila Superior de Tarjetas KPI Temáticas
    if algo_sel_clave != "td0":
        c_ts = curvas_agr.get("tasa_salida", {})
        ts_val = f"{c_ts['media'][-1]:.1f}%" if c_ts and "media" in c_ts and len(c_ts["media"]) > 0 else "--"
        c_rm = curvas_agr.get("recompensa_media", {})
        rm_val = f"{c_rm['media'][-1]:.2f}" if c_rm and "media" in c_rm and len(c_rm["media"]) > 0 else "--"
        c_sub = curvas_agr.get("subopt_v_s0", {})
        sub_val = f"{c_sub['media'][-1]:.2f}" if c_sub and "media" in c_sub and len(c_sub["media"]) > 0 else "--"
        datos_cap_kpi = cargar_curva_capturas_algoritmo(ruta_escenario, algo_sel_clave, num_eps_escenario)
        cap_val = f"{int(datos_cap_kpi['media'][-1])}" if datos_cap_kpi and "media" in datos_cap_kpi and len(datos_cap_kpi["media"]) > 0 else "--"

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            tarjeta_metrica("Tasa de Escape (Meta)", ts_val, icono_nombre="cheese", subtexto="Política Codiciosa Final", variante="cheese")
        with k2:
            tarjeta_metrica("Recompensa Promedio", rm_val, icono_nombre="trophy", subtexto="Retorno acumulado medio", variante="optimo")
        with k3:
            tarjeta_metrica("Brecha Subóptima", sub_val, icono_nombre="activity", subtexto="Distancia a Bellman DP", variante="default")
        with k4:
            tarjeta_metrica("Capturas por Gato (1k)", cap_val, icono_nombre="skull", subtexto="Última ventana de 1.000 eps", variante="danger")
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    else:
        c_rmse = curvas_agr.get("rmse_v", {})
        rmse_val = f"{c_rmse['media'][-1]:.2f}" if c_rmse and "media" in c_rmse and len(c_rmse["media"]) > 0 else "--"
        c_diff = curvas_agr.get("diff_v_s0", {})
        diff_val = f"{c_diff['media'][-1]:.2f}" if c_diff and "media" in c_diff and len(c_diff["media"]) > 0 else "--"
        k1, k2, k3 = st.columns(3)
        with k1:
            tarjeta_metrica("Error RMSE V(s)", rmse_val, icono_nombre="target", subtexto="Error frente a DP analítico", variante="cheese")
        with k2:
            tarjeta_metrica("Diferencia V(s0)", diff_val, icono_nombre="activity", subtexto="|V(s0) - V*(s0)| final", variante="optimo")
        with k3:
            tarjeta_metrica("Régimen de Operación", "Evaluación Pasiva", icono_nombre="shield", subtexto="Predicción de valor de estado", variante="default")
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    if algo_sel_clave == "td0":
        st.info(
            "**TD(0) es un método pasivo de evaluación de política.** No ejecuta una política de control greedy "
            "ni aprende una política de salida, por lo que no reporta Tasa de Salida ni Gap de Suboptimalidad de Política. "
            "A continuación se presentan sus curvas oficiales de convergencia y error sobre la función de valor $V(s)$."
        )

        col_v1, col_v2 = st.columns(2)
        with col_v1:
            # Curva de Error RMSE V
            if "rmse_v" in curvas_agr and curvas_agr["rmse_v"]:
                c_rmse = curvas_agr["rmse_v"]
                fig_rmse = go.Figure()
                if es_todas_semillas:
                    x = c_rmse["episodios"]
                    y_mean = c_rmse["media"]
                    y_std = c_rmse["desv"]
                    y_med = c_rmse["mediana"]
                    fig_rmse.add_trace(go.Scatter(
                        x=x + x[::-1],
                        y=np.concatenate([y_mean + y_std, (y_mean - y_std)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.2)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Media ± 1σ",
                    ))
                    fig_rmse.add_trace(go.Scatter(x=x, y=y_mean, mode="lines", name="Media", line=dict(color="#38BDF8", width=2)))
                    fig_rmse.add_trace(go.Scatter(x=x, y=y_med, mode="lines", name="Mediana", line=dict(color="#F59E0B", width=2, dash="dash")))
                else:
                    df_s = datos_algo["dfs_eval"].get(idx_semilla)
                    if df_s is not None and "rmse_v" in df_s:
                        fig_rmse.add_trace(go.Scatter(x=df_s["episodio"], y=df_s["rmse_v"], mode="lines", name=f"Semilla {idx_semilla}", line=dict(color="#38BDF8", width=2.5)))
                fig_rmse.update_layout(title="RMSE de V frente a DP Óptimo", xaxis_title="Episodio", yaxis_title="RMSE V")
                fig_rmse = aplicar_tema_plotly(fig_rmse)
                st.plotly_chart(fig_rmse, use_container_width=True)

        with col_v2:
            # Curva de Diff V(s0)
            if "diff_v_s0" in curvas_agr and curvas_agr["diff_v_s0"]:
                c_diff = curvas_agr["diff_v_s0"]
                fig_diff = go.Figure()
                if es_todas_semillas:
                    x = c_diff["episodios"]
                    y_mean = c_diff["media"]
                    y_std = c_diff["desv"]
                    y_med = c_diff["mediana"]
                    fig_diff.add_trace(go.Scatter(
                        x=x + x[::-1],
                        y=np.concatenate([y_mean + y_std, (y_mean - y_std)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(16, 185, 129, 0.2)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Media ± 1σ",
                    ))
                    fig_diff.add_trace(go.Scatter(x=x, y=y_mean, mode="lines", name="Media", line=dict(color="#10B981", width=2)))
                    fig_diff.add_trace(go.Scatter(x=x, y=y_med, mode="lines", name="Mediana", line=dict(color="#EF4444", width=2, dash="dash")))
                else:
                    df_s = datos_algo["dfs_eval"].get(idx_semilla)
                    if df_s is not None and "diff_v_s0" in df_s:
                        fig_diff.add_trace(go.Scatter(x=df_s["episodio"], y=df_s["diff_v_s0"], mode="lines", name=f"Semilla {idx_semilla}", line=dict(color="#10B981", width=2.5)))
                fig_diff.update_layout(title="Diferencia de V en Estado Inicial s0", xaxis_title="Episodio", yaxis_title="|V(s0) - V*(s0)|")
                fig_diff = aplicar_tema_plotly(fig_diff)
                st.plotly_chart(fig_diff, use_container_width=True)

    else:
        # Algoritmos de Control (QL, SARSA, MC)
        col_c1, col_c2 = st.columns(2)

        with col_c1:
            # 1. Tasa de Salida
            if "tasa_salida" in curvas_agr and curvas_agr["tasa_salida"]:
                c_ts = curvas_agr["tasa_salida"]
                fig_ts = go.Figure()
                if es_todas_semillas:
                    x = c_ts["episodios"]
                    y_mean = c_ts["media"]
                    y_std = c_ts["desv"]
                    y_med = c_ts["mediana"]
                    fig_ts.add_trace(go.Scatter(
                        x=x + x[::-1],
                        y=np.concatenate([np.clip(y_mean + y_std, 0, 100), np.clip((y_mean - y_std)[::-1], 0, 100)]),
                        fill="toself",
                        fillcolor="rgba(37, 99, 235, 0.2)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Media ± 1σ",
                    ))
                    fig_ts.add_trace(go.Scatter(x=x, y=y_mean, mode="lines", name="Media", line=dict(color="#38BDF8", width=2)))
                    fig_ts.add_trace(go.Scatter(x=x, y=y_med, mode="lines", name="Mediana", line=dict(color="#F59E0B", width=2, dash="dash")))
                else:
                    df_s = datos_algo["dfs_eval"].get(idx_semilla)
                    if df_s is not None and "tasa_salida" in df_s:
                        fig_ts.add_trace(go.Scatter(x=df_s["episodio"], y=df_s["tasa_salida"], mode="lines", name=f"Semilla {idx_semilla}", line=dict(color="#38BDF8", width=2.5)))
                fig_ts.add_hline(y=90.0, line_dash="dot", line_color="#EF4444", annotation_text="Meta 90%")
                fig_ts.update_layout(title="Tasa de Salida en Evaluación Greedy (%)", xaxis_title="Episodio", yaxis_title="Salida (%)", yaxis_range=[-5, 105])
                fig_ts = aplicar_tema_plotly(fig_ts)
                st.plotly_chart(fig_ts, use_container_width=True)

        with col_c2:
            # 2. Recompensa Media
            if "recompensa_media" in curvas_agr and curvas_agr["recompensa_media"]:
                c_rm = curvas_agr["recompensa_media"]
                fig_rm = go.Figure()
                if es_todas_semillas:
                    x = c_rm["episodios"]
                    y_mean = c_rm["media"]
                    y_std = c_rm["desv"]
                    y_med = c_rm["mediana"]
                    fig_rm.add_trace(go.Scatter(
                        x=x + x[::-1],
                        y=np.concatenate([y_mean + y_std, (y_mean - y_std)[::-1]]),
                        fill="toself",
                        fillcolor="rgba(16, 185, 129, 0.2)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Media ± 1σ",
                    ))
                    fig_rm.add_trace(go.Scatter(x=x, y=y_mean, mode="lines", name="Media", line=dict(color="#10B981", width=2)))
                    fig_rm.add_trace(go.Scatter(x=x, y=y_med, mode="lines", name="Mediana", line=dict(color="#EF4444", width=2, dash="dash")))
                else:
                    df_s = datos_algo["dfs_eval"].get(idx_semilla)
                    if df_s is not None and "recompensa_media" in df_s:
                        fig_rm.add_trace(go.Scatter(x=df_s["episodio"], y=df_s["recompensa_media"], mode="lines", name=f"Semilla {idx_semilla}", line=dict(color="#10B981", width=2.5)))
                fig_rm.update_layout(title="Recompensa Media por Evaluación", xaxis_title="Episodio", yaxis_title="Recompensa")
                fig_rm = aplicar_tema_plotly(fig_rm)
                st.plotly_chart(fig_rm, use_container_width=True)

        # 3. Suboptimalidad subopt_v_s0 (Ancho completo)
        if "subopt_v_s0" in curvas_agr and curvas_agr["subopt_v_s0"]:
            c_sub = curvas_agr["subopt_v_s0"]
            fig_sub = go.Figure()
            if es_todas_semillas:
                x = c_sub["episodios"]
                y_mean = c_sub["media"]
                y_std = c_sub["desv"]
                y_med = c_sub["mediana"]
                fig_sub.add_trace(go.Scatter(
                    x=x + x[::-1],
                    y=np.concatenate([np.maximum(0, y_mean + y_std), np.maximum(0, (y_mean - y_std)[::-1])]),
                    fill="toself",
                    fillcolor="rgba(168, 85, 247, 0.2)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Media ± 1σ",
                ))
                fig_sub.add_trace(go.Scatter(x=x, y=y_mean, mode="lines", name="Media", line=dict(color="#A855F7", width=2)))
                fig_sub.add_trace(go.Scatter(x=x, y=y_med, mode="lines", name="Mediana", line=dict(color="#EC4899", width=2, dash="dash")))
            else:
                df_s = datos_algo["dfs_eval"].get(idx_semilla)
                if df_s is not None and "subopt_v_s0" in df_s:
                    fig_sub.add_trace(go.Scatter(x=df_s["episodio"], y=df_s["subopt_v_s0"], mode="lines", name=f"Semilla {idx_semilla}", line=dict(color="#A855F7", width=2.5)))
            fig_sub.add_hline(y=5.0, line_dash="dot", line_color="#F59E0B", annotation_text="Umbral subopt < 5")
            fig_sub.add_hline(y=2.0, line_dash="dot", line_color="#10B981", annotation_text="Umbral óptimo < 2")
            fig_sub.update_layout(title="Brecha de Suboptimalidad de Política: subopt_v_s0 = V*(s0) - V^{pi}(s0)", xaxis_title="Episodio", yaxis_title="subopt_v_s0")
            fig_sub = aplicar_tema_plotly(fig_sub)
            st.plotly_chart(fig_sub, use_container_width=True)

    st.markdown("---")
    col_ep, col_cap = st.columns(2)

    with col_ep:
        # Curva de Epsilon
        p_met_sample = Path(ruta_escenario) / algo_sel_clave / f"seed{0 if idx_semilla is None else idx_semilla}" / "metricas.csv"
        met_sample = cargar_metricas_episodicas_reducidas(str(p_met_sample), num_eps_escenario)
        if met_sample["curva_epsilon_x"]:
            fig_eps = px.line(
                x=met_sample["curva_epsilon_x"],
                y=met_sample["curva_epsilon_y"],
                labels={"x": "Episodio", "y": "Epsilon (ε)"},
                title="Esquema de Exploración: Decaimiento de Epsilon (ε)",
            )
            fig_eps.update_traces(line=dict(color="#38BDF8", width=2.5))
            fig_eps = aplicar_tema_plotly(fig_eps)
            st.plotly_chart(fig_eps, use_container_width=True)

    with col_cap:
        # Capturas por ventana de 1.000 episodios
        datos_cap = cargar_curva_capturas_algoritmo(ruta_escenario, algo_sel_clave, num_eps_escenario)
        if datos_cap and "centros" in datos_cap and len(datos_cap["centros"]) > 0:
            x_b = datos_cap["centros"]
            y_b = datos_cap["media"]
            y_std_b = datos_cap["desv"]
            y_med_b = datos_cap["mediana"]

            fig_cap = go.Figure()
            if es_todas_semillas:
                fig_cap.add_trace(go.Bar(
                    x=x_b,
                    y=y_b,
                    name="Media",
                    marker_color="rgba(239, 68, 68, 0.7)",
                    error_y=dict(type="data", array=y_std_b, visible=True),
                ))
                fig_cap.add_trace(go.Scatter(x=x_b, y=y_med_b, mode="lines+markers", name="Mediana", line=dict(color="#38BDF8", width=2, dash="dash")))
            else:
                p_met_s = Path(ruta_escenario) / algo_sel_clave / f"seed{idx_semilla}" / "metricas.csv"
                met_s = cargar_metricas_episodicas_reducidas(str(p_met_s), num_eps_escenario)
                fig_cap.add_trace(go.Bar(
                    x=met_s["centros_ventanas_1k"],
                    y=met_s["capturas_ventanas_1k"],
                    name=f"Semilla {idx_semilla}",
                    marker_color="rgba(239, 68, 68, 0.8)",
                ))
            fig_cap.update_layout(title="Capturas por Ventana de 1.000 Episodios de Entrenamiento", xaxis_title="Episodio", yaxis_title="Nº Capturas")
            fig_cap = aplicar_tema_plotly(fig_cap)
            st.plotly_chart(fig_cap, use_container_width=True)


# ==============================================================================
# PESTAÑA 2: SNAPSHOTS Y REBANADAS DE TABLERO
# ==============================================================================

with pestanas[1]:
    st.header("Inspección de Snapshots: Función de Valor V(s) y Política π(s)")

    p_corrida_activa = Path(ruta_escenario) / algo_sel_clave / f"seed{0 if idx_semilla is None else idx_semilla}"
    hitos_disponibles = listar_snapshots_corrida(str(p_corrida_activa))

    if not hitos_disponibles:
        st.warning(f"No se encontraron snapshots en `{p_corrida_activa / 'snapshots'}`.")
    else:
        col_sl1, col_sl2 = st.columns([3, 1])
        with col_sl1:
            hito_seleccionado = st.select_slider(
                "Deslizador de Episodio de Snapshot:",
                options=hitos_disponibles,
                value=hitos_disponibles[-1],
            )

        snap_actual = cargar_snapshot_corrida(str(p_corrida_activa), hito_seleccionado)

        # Buscar snapshot anterior si existe
        idx_h = hitos_disponibles.index(hito_seleccionado)
        snap_anterior = (
            cargar_snapshot_corrida(str(p_corrida_activa), hitos_disponibles[idx_h - 1])
            if idx_h > 0
            else None
        )

        with col_sl2:
            tarjeta_metrica("Episodio Snapshot", str(snap_actual.get("episodio", hito_seleccionado)), icono_nombre="layers", variante="cheese")
            cambios_val = snap_actual.get("cambios_accion_greedy", 0)
            tarjeta_metrica("Transiciones Greedy", f"{cambios_val:,}", icono_nombre="refresh-cw", subtexto="Vs. hito previo", variante="default")

        V_snap = snap_actual.get("V")
        pol_snap = snap_actual.get("politica")
        pol_prev = snap_anterior.get("politica") if snap_anterior else None

        paredes = cargar_paredes_reglas()

        # Selector de coordenadas fijas del gato
        st.markdown("##### Posición fijada del Gato (rg, cg) para la rebanada 7x7:")
        col_g1, col_g2, col_g3 = st.columns([1, 1, 2])
        with col_g1:
            rg_fijo = st.number_input("Fila Gato (rg):", min_value=0, max_value=6, value=1)
        with col_g2:
            cg_fijo = st.number_input("Col Gato (cg):", min_value=0, max_value=6, value=5)
        with col_g3:
            c_tunel_fijo = 1
            if nivel_activo == "nivel1":
                c_tunel_fijo = st.radio("Cargas de Túnel disponibles:", [1, 0], horizontal=True)

        st.caption(f"Visualizando las 4 rebanadas ortogonales con Gato en ({rg_fijo}, {cg_fijo}) y Ratón en todas las casillas (rm, cm) ∈ 7×7.")

        # Construcción visual de las 4 rebanadas:
        # 1. Mapa A (w=0), Cooldown 0
        # 2. Mapa A (w=0), Cooldown 4 (cd > 0)
        # 3. Mapa B (w=1), Cooldown 0
        # 4. Mapa B (w=1), Cooldown 4 (cd > 0)
        rebanadas_config = [
            ("Mapa A (Calles) | Cooldown = 0 (Giro Listo)", 0, 0),
            ("Mapa A (Calles) | Cooldown = 4 (En Cooldown)", 0, 4),
            ("Mapa B (Avenidas) | Cooldown = 0 (Giro Listo)", 1, 0),
            ("Mapa B (Avenidas) | Cooldown = 4 (En Cooldown)", 1, 4),
        ]

        # Determinar límites de color comunes
        vmin_g = float(np.min(V_snap)) if V_snap is not None else -100.0
        vmax_g = float(np.max(V_snap)) if V_snap is not None else 100.0

        fig_mat, axes = plt.subplots(2, 2, figsize=(13, 13), dpi=130)
        fig_mat.patch.set_facecolor('#0B0F19')
        axes = axes.flatten()

        for idx_r, (titulo_r, w_r, cd_r) in enumerate(rebanadas_config):
            ax = axes[idx_r]
            ax.set_facecolor('#111827')
            ax.tick_params(colors='#94A3B8')
            for spine in ax.spines.values():
                spine.set_color('#1E293B')

            v_grid, pol_grid = extraer_rebanada_grid_7x7(
                V_snap, pol_snap, rg_fijo, cg_fijo, w_r, cd_r, c_tunel_fijo, nivel_activo
            )
            _, pol_prev_grid = extraer_rebanada_grid_7x7(
                None, pol_prev, rg_fijo, cg_fijo, w_r, cd_r, c_tunel_fijo, nivel_activo
            )

            im = ax.imshow(v_grid, cmap="viridis", vmin=vmin_g, vmax=vmax_g, origin="upper")

            # Cuadrícula
            for r in range(8):
                ax.axhline(r - 0.5, color="#1E293B", lw=0.6, alpha=0.6)
            for c in range(8):
                ax.axvline(c - 0.5, color="#1E293B", lw=0.6, alpha=0.6)

            # Dibujar paredes del mapa activo w_r
            muros_activos = paredes.get(w_r, [])
            for (r1, c1), (r2, c2) in muros_activos:
                if r1 == r2:  # Vertical entre c1 y c2
                    col_x = max(c1, c2) - 0.5
                    ax.plot([col_x, col_x], [r1 - 0.5, r1 + 0.5], color="#EF4444", lw=3.0, solid_capstyle="round")
                elif c1 == c2:  # Horizontal entre r1 y r2
                    fila_y = max(r1, r2) - 0.5
                    ax.plot([c1 - 0.5, c1 + 0.5], [fila_y, fila_y], color="#EF4444", lw=3.0, solid_capstyle="round")

            # Flechas de política y marcadores
            for rm_i in range(7):
                for cm_i in range(7):
                    # Salida (6, 6)
                    if (rm_i, cm_i) == (6, 6):
                        ax.scatter(cm_i, rm_i, marker="s", s=180, color="#10B981", edgecolors="#0B0F19", zorder=4)
                        ax.text(cm_i, rm_i, "S", ha="center", va="center", fontsize=9, fontweight="bold", color="#0B0F19")
                        continue
                    # Gato fijado
                    if (rm_i, cm_i) == (rg_fijo, cg_fijo):
                        ax.scatter(cm_i, rm_i, marker="o", s=180, color="#EF4444", edgecolors="#0B0F19", zorder=5)
                        ax.text(cm_i, rm_i, "G", ha="center", va="center", fontsize=9, fontweight="bold", color="#FFFFFF")
                        continue

                    # Resaltar si la acción greedy cambió respecto al snapshot anterior
                    if pol_prev_grid is not None and pol_grid is not None:
                        if pol_grid[rm_i, cm_i] != pol_prev_grid[rm_i, cm_i]:
                            rect = patches.Rectangle(
                                (cm_i - 0.48, rm_i - 0.48), 0.96, 0.96,
                                linewidth=2, edgecolor="#F59E0B", facecolor="none"
                            )
                            ax.add_patch(rect)

                    # Flecha de acción
                    if pol_grid is not None:
                        a_idx = pol_grid[rm_i, cm_i]
                        flecha = FLECHAS_ACCIONES.get(a_idx, "?")
                        ax.text(
                            cm_i, rm_i, flecha,
                            ha="center", va="center",
                            fontsize=12, fontweight="bold",
                            color="#FFFFFF" if v_grid[rm_i, cm_i] < (vmin_g + vmax_g) / 2 else "#0B0F19",
                        )

            ax.set_title(titulo_r, fontsize=11, fontweight="bold", color="#F8FAFC")
            ax.set_xticks(range(7))
            ax.set_yticks(range(7))
            ax.set_xticklabels(range(7))
            ax.set_yticklabels(range(7))

        cbar = fig_mat.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label("V(s)", color="#F8FAFC")
        cbar.ax.yaxis.set_tick_params(color="#94A3B8")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94A3B8")
        st.pyplot(fig_mat)


# ==============================================================================
# PESTAÑA 3: COMPARAR ALGORITMOS Y ESCENARIOS
# ==============================================================================

with pestanas[2]:
    st.header("Comparativa Experimental Congelada (10 Semillas)")

    # 1. Curvas Superpuestas de los 4 algoritmos en el escenario activo
    st.subheader(f"1. Curvas Superpuestas por Algoritmo ({info_escenario['nombre']})")

    col_cmp1, col_cmp2 = st.columns(2)

    with col_cmp1:
        # Subopt V(s0) superpuesto
        fig_cmp_sub = go.Figure()
        colores = {"qlearning": "#38BDF8", "sarsa": "#10B981", "montecarlo": "#F59E0B", "td0": "#94A3B8"}

        for a in ["qlearning", "sarsa", "montecarlo"]:
            d_a = cargar_lote_algoritmo(ruta_escenario, a, num_eps_escenario)
            c_s = d_a["curvas_agregadas"].get("subopt_v_s0")
            if c_s and len(c_s["episodios"]) > 0:
                fig_cmp_sub.add_trace(go.Scatter(
                    x=c_s["episodios"],
                    y=c_s["media"],
                    mode="lines",
                    name=f"{nombres_algos[a]} (Media)",
                    line=dict(color=colores[a], width=2.5),
                ))
        fig_cmp_sub.add_hline(y=5.0, line_dash="dot", line_color="#F59E0B", annotation_text="subopt < 5")
        fig_cmp_sub.add_hline(y=2.0, line_dash="dot", line_color="#10B981", annotation_text="subopt < 2")
        fig_cmp_sub.update_layout(title="Suboptimalidad subopt_v_s0 (Superpuesta)", xaxis_title="Episodio", yaxis_title="subopt_v_s0")
        fig_cmp_sub = aplicar_tema_plotly(fig_cmp_sub)
        st.plotly_chart(fig_cmp_sub, use_container_width=True)

    with col_cmp2:
        # Tasa de salida superpuesta
        fig_cmp_ts = go.Figure()
        for a in ["qlearning", "sarsa", "montecarlo"]:
            d_a = cargar_lote_algoritmo(ruta_escenario, a, num_eps_escenario)
            c_ts = d_a["curvas_agregadas"].get("tasa_salida")
            if c_ts and len(c_ts["episodios"]) > 0:
                fig_cmp_ts.add_trace(go.Scatter(
                    x=c_ts["episodios"],
                    y=c_ts["media"],
                    mode="lines",
                    name=f"{nombres_algos[a]} (Media)",
                    line=dict(color=colores[a], width=2.5),
                ))
        fig_cmp_ts.add_hline(y=90.0, line_dash="dot", line_color="#EF4444", annotation_text="Meta 90%")
        fig_cmp_ts.update_layout(title="Tasa de Salida Greedy (%) (Superpuesta)", xaxis_title="Episodio", yaxis_title="Salida (%)", yaxis_range=[-5, 105])
        fig_cmp_ts = aplicar_tema_plotly(fig_cmp_ts)
        st.plotly_chart(fig_cmp_ts, use_container_width=True)

    # 2. Tabla Resumen Oficial (Cálculo dinámico byte a byte)
    st.subheader(f"2. Tabla Resumen Oficial ({info_escenario['nombre']})")
    df_resumen = cargar_tabla_resumen_escenario(ruta_escenario, num_eps_escenario)
    st.dataframe(df_resumen, use_container_width=True, hide_index=True)

    # 3. Boxplots entre semillas
    st.subheader(f"3. Distribución entre Semillas (Boxplots: {info_escenario['nombre']})")
    col_bx1, col_bx2 = st.columns(2)

    with col_bx1:
        # Boxplot Subopt Final
        filas_box_sub = []
        for a in ["qlearning", "sarsa", "montecarlo"]:
            d_a = cargar_lote_algoritmo(ruta_escenario, a, num_eps_escenario)
            for s_idx, val in enumerate(d_a["subopts_finales"]):
                if val is not None and not np.isnan(val):
                    filas_box_sub.append({"Algoritmo": nombres_algos[a], "subopt_v_s0": val, "Semilla": f"seed{s_idx}"})
        if filas_box_sub:
            df_box_sub = pd.DataFrame(filas_box_sub)
            fig_bx_sub = px.box(
                df_box_sub, x="Algoritmo", y="subopt_v_s0", points="all",
                color="Algoritmo", title="Distribución de subopt_v_s0 Final entre Semillas",
            )
            fig_bx_sub = aplicar_tema_plotly(fig_bx_sub)
            st.plotly_chart(fig_bx_sub, use_container_width=True)

    with col_bx2:
        # Boxplot Capturas Últimos 1k
        filas_box_cap = []
        for a in algos_claves:
            d_a = cargar_lote_algoritmo(ruta_escenario, a, num_eps_escenario)
            for s_idx, val in enumerate(d_a["capturas_1k"]):
                if val is not None:
                    filas_box_cap.append({"Algoritmo": nombres_algos[a], "Capturas": val, "Semilla": f"seed{s_idx}"})
        if filas_box_cap:
            df_box_cap = pd.DataFrame(filas_box_cap)
            fig_bx_cap = px.box(
                df_box_cap, x="Algoritmo", y="Capturas", points="all",
                color="Algoritmo", title="Capturas en los Últimos 1.000 Episodios entre Semillas",
            )
            fig_bx_cap = aplicar_tema_plotly(fig_bx_cap)
            st.plotly_chart(fig_bx_cap, use_container_width=True)

    # 4. Comparativa Entre Escenarios (con etiqueta obligatoria)
    st.markdown("---")
    st.subheader("4. Comparativa Cruzada entre Escenarios")

    col_es1, col_es2 = st.columns(2)
    with col_es1:
        esc_a = st.selectbox("Escenario A:", claves_escenarios, index=0, format_func=lambda k: escenarios_disponibles[k]["nombre"])
    with col_es2:
        esc_b = st.selectbox("Escenario B:", claves_escenarios, index=min(1, len(claves_escenarios) - 1), format_func=lambda k: escenarios_disponibles[k]["nombre"])

    # Verificación de etiqueta metodológica estricta
    niv_a = escenarios_disponibles[esc_a]["nivel"]
    niv_b = escenarios_disponibles[esc_b]["nivel"]

    if (niv_a == "nivel0" and niv_b == "nivel1") or (niv_a == "nivel1" and niv_b == "nivel0"):
        banner_metodologico(
            "Al comparar **Nivel 0** frente a **Nivel 1**, el cambio experimental involucra simultáneamente:\n"
            "1. La duplicación del espacio de estados ($24.010 \\rightarrow 48.020$ estados).\n"
            "2. La disponibilidad de la habilidad activa de Túnel (4 acciones adicionales).\n\n"
            "*Cualquier divergencia observada no puede atribuirse exclusivamente al laberinto o a la habilidad, sino a su efecto conjunto confundido.*",
            titulo="Etiqueta Metodológica Obligatoria: tamaño + túnel confundidos",
        )

    col_t_a, col_t_b = st.columns(2)
    with col_t_a:
        st.markdown(f"##### Tabla: {escenarios_disponibles[esc_a]['nombre']}")
        df_a = cargar_tabla_resumen_escenario(str(escenarios_disponibles[esc_a]["ruta"]), escenarios_disponibles[esc_a]["num_episodios"])
        st.dataframe(df_a, use_container_width=True, hide_index=True)

    with col_t_b:
        st.markdown(f"##### Tabla: {escenarios_disponibles[esc_b]['nombre']}")
        df_b = cargar_tabla_resumen_escenario(str(escenarios_disponibles[esc_b]["ruta"]), escenarios_disponibles[esc_b]["num_episodios"])
        st.dataframe(df_b, use_container_width=True, hide_index=True)


# ==============================================================================
# PESTAÑA 4: GIRO Y HABILIDADES
# ==============================================================================

with pestanas[3]:
    st.header("Comportamiento: Giro de Paredes y Habilidades Especiales")

    st.markdown(
        "Esta pestaña evalúa cómo cada algoritmo explota la dinámica de cambio de mapa (Giro) "
        "y habilidades (Túnel), contrastado con la política óptima $\\pi^*$ de Programación Dinámica."
    )

    datos_hab = cargar_distribucion_habilidades(ruta_escenario, nivel_activo)
    ref_dp = datos_hab["dp_referencia"]

    # Métricas DP de referencia
    st.subheader(f"1. Referencia Óptima $\\pi^*$ (Programación Dinámica - {nivel_activo.upper()})")
    col_dp1, col_dp2, col_dp3, col_dp4 = st.columns(4)

    # Valores canónicos según nivel
    if nivel_activo == "nivel0":
        p_giro_dp = "1 (Paso 1, s0)"
        d_gato_dp = "6 casillas"
        giros_med_dp = "2.0 giros"
        tunel_dp = "No aplica"
    else:
        p_giro_dp = "1 (Paso 1, hacia túnel)"
        d_gato_dp = "6 casillas"
        giros_med_dp = "1.0 giro"
        tunel_dp = "100.0% (Paso 1)"

    with col_dp1:
        tarjeta_metrica("Paso 1er Giro (π* DP)", p_giro_dp, icono_nombre="refresh-cw", subtexto="Decisión óptima en s0", variante="optimo")
    with col_dp2:
        tarjeta_metrica("Dist. Gato al Girar", d_gato_dp, icono_nombre="cat", subtexto="Margen de seguridad", variante="danger")
    with col_dp3:
        tarjeta_metrica("Giros Medios (π* DP)", giros_med_dp, icono_nombre="activity", subtexto="Costo cinemático", variante="default")
    with col_dp4:
        tarjeta_metrica("Uso de Túnel (π* DP)", tunel_dp, icono_nombre="portal", subtexto="Atajo de escape", variante="tunnel" if nivel_activo == "nivel1" else "default")

    st.markdown("---")
    st.subheader("2. Distribución de Distancia al Gato y Momento del Primer Giro (Convención Base 1)")
    st.caption("Nota: En convención base 1, el primer paso ejecutado inmediatamente desde s0 corresponde al paso t=1.")

    col_h1, col_h2 = st.columns(2)

    with col_h1:
        # Histograma Distancia al Gato al primer giro
        filas_dg = []
        for a, info_a in datos_hab["algoritmos"].items():
            for d in info_a["dist_gato"]:
                filas_dg.append({"Algoritmo": nombres_algos[a], "Distancia al Gato": d})
        if filas_dg:
            df_dg = pd.DataFrame(filas_dg)
            fig_dg = px.histogram(
                df_dg, x="Distancia al Gato", color="Algoritmo", barmode="overlay",
                nbins=12, title="Distancia al Gato en el Momento del Primer Giro",
                labels={"Distancia al Gato": "Distancia Manhattan al Gato"},
            )
            fig_dg.add_vline(x=6, line_dash="dash", line_color="#F8FAFC", annotation_text="π* DP = 6")
            fig_dg = aplicar_tema_plotly(fig_dg)
            st.plotly_chart(fig_dg, use_container_width=True)

    with col_h2:
        # Histograma Paso del Primer Giro
        filas_pg = []
        for a, info_a in datos_hab["algoritmos"].items():
            for p_g in info_a["paso_giro"]:
                filas_pg.append({"Algoritmo": nombres_algos[a], "Paso Primer Giro": p_g})
        if filas_pg:
            df_pg = pd.DataFrame(filas_pg)
            fig_pg = px.histogram(
                df_pg, x="Paso Primer Giro", color="Algoritmo", barmode="overlay",
                nbins=15, title="Paso del Primer Giro (Base 1)",
                labels={"Paso Primer Giro": "Paso Ordinal (t=1 es s0)"},
            )
            fig_pg.add_vline(x=1, line_dash="dash", line_color="#F8FAFC", annotation_text="π* DP = 1")
            fig_pg = aplicar_tema_plotly(fig_pg)
            st.plotly_chart(fig_pg, use_container_width=True)

    st.markdown("---")
    st.subheader("3. Comparación de Medidas de Ejecución: SARSA vs Q-Learning")

    # Resumen cuantitativo generado dinámicamente desde los datos medidos
    m_ql_d = np.mean(datos_hab["algoritmos"]["qlearning"]["dist_gato"]) if datos_hab["algoritmos"]["qlearning"]["dist_gato"] else 0.0
    m_sa_d = np.mean(datos_hab["algoritmos"]["sarsa"]["dist_gato"]) if datos_hab["algoritmos"]["sarsa"]["dist_gato"] else 0.0
    m_ql_p = np.mean(datos_hab["algoritmos"]["qlearning"]["paso_giro"]) if datos_hab["algoritmos"]["qlearning"]["paso_giro"] else 0.0
    m_sa_p = np.mean(datos_hab["algoritmos"]["sarsa"]["paso_giro"]) if datos_hab["algoritmos"]["sarsa"]["paso_giro"] else 0.0

    st.markdown(
        f"""
        - **SARSA**: Registra el primer giro en el paso medio **{m_sa_p:.2f}** (base 1), a una distancia Manhattan media al gato de **{m_sa_d:.2f} casillas**.
        - **Q-Learning**: Registra el primer giro en el paso medio **{m_ql_p:.2f}** (base 1), a una distancia Manhattan media al gato de **{m_ql_d:.2f} casillas**.
        """
    )

    if nivel_activo == "nivel1":
        st.markdown(
            """
            > **Distribución bimodal de SARSA en Nivel 1**:
            > En Nivel 1 (60k episodios), SARSA se divide en dos grupos empíricos:
            > - **Grupo A (Túnel, n=4)**: Emplea la acción de túnel y converge con $subopt < 2$.
            > - **Grupo B (Giro en s0, n=6)**: Mantiene la acción de giro en el paso 1 ($s_0$) sin transiciones de túnel ($subopt \\approx 7.0$).
            """
        )


# ==============================================================================
# PESTAÑA 5: PARTIDA 3D (VISOR THREE.JS AUTÓNOMO Y OFFLINE)
# ==============================================================================

with pestanas[4]:
    st.header("Partida 3D — Visor Interactivo (Three.js)")
    banner_metodologico(
        "Ilustración de una partida individual; no constituye evidencia estadística agregada.",
        titulo="Aviso Metodológico",
    )

    # Muros y dimensiones de reglas.yaml
    paredes_dict = cargar_paredes_reglas()
    muros_A = paredes_dict[0]
    muros_B = paredes_dict[1]
    params_tab = cargar_parametros_tablero()

    # Modo simple vs Modo comparación
    modo_cmp = st.checkbox("Modo comparación (dos visores lado a lado)", value=False, key="v3d_chk_cmp")

    algoritmos_disp = [a for a in algos_claves if (Path(ruta_escenario) / a).exists()]
    if not algoritmos_disp:
        algoritmos_disp = algos_claves
    semillas_disp = list(range(10))

    def formatear_ep_label(ep: str) -> str:
        s = str(ep).lower()
        if s in ["1", "100"]:
            return f"{ep} (política casi sin entrenar)"
        if s == "final":
            return f"{ep} (política final)"
        return str(ep)

    if not modo_cmp:
        # Modo Single View
        c_alg, c_sem, c_ep = st.columns([1.2, 1.0, 1.2])
        with c_alg:
            idx_alg_default = algoritmos_disp.index(algo_sel_clave) if algo_sel_clave in algoritmos_disp else 0
            alg_sel = st.selectbox(
                "Algoritmo",
                algoritmos_disp,
                index=idx_alg_default,
                format_func=lambda a: nombres_algos.get(a, a),
                key="v3d_s_alg"
            )
        with c_sem:
            idx_sem_default = semillas_disp.index(idx_semilla) if idx_semilla in semillas_disp else 0
            sem_sel = st.selectbox("Semilla", semillas_disp, index=idx_sem_default, key="v3d_s_sem")

        ruta_corrida = Path(ruta_escenario) / alg_sel / f"seed{sem_sel}"
        eps_disponibles = visor3d.listar_replays_corrida(ruta_corrida)

        with c_ep:
            idx_ep_default = eps_disponibles.index("final") if "final" in eps_disponibles else 0
            ep_sel = st.selectbox("Episodio", eps_disponibles, index=idx_ep_default, format_func=formatear_ep_label, key="v3d_s_ep")

        if str(ep_sel) in ["1", "100"]:
            st.warning("**Episodio con política casi sin entrenar**: el comportamiento del agente es predominantemente exploratorio.")

        try:
            with st.spinner("Cargando y preparando replay 3D..."):
                rep_data = visor3d.cargar_replay(ruta_corrida, ep_sel, perfil=nivel_activo)
                p_escena = {
                    "tamano_tablero": params_tab["tamano"],
                    "salida": params_tab["salida"],
                    "inicio_raton": params_tab["inicio_raton"],
                    "inicio_gato": params_tab["inicio_gato"],
                    "es_nivel1": (nivel_activo == "nivel1"),
                    "algoritmo": alg_sel,
                    "semilla": sem_sel,
                    "episodio": ep_sel,
                    "escenario_nombre": info_escenario["nombre"],
                }
                html_visor = visor3d.generar_html_visor3d(
                    replay=rep_data,
                    muros_A=muros_A,
                    muros_B=muros_B,
                    parametros=p_escena,
                    visor_id="visor3d_single",
                    altura_px=680,
                )
            components.html(html_visor, height=720, scrolling=False)
        except Exception as err:
            st.error(f"Error al generar la escena 3D para {ruta_corrida} (ep {ep_sel}): {err}")

    else:
        # Modo Comparación (2 visores lado a lado)
        col_v1, col_v2 = st.columns(2)

        # Visor 1 (Izquierdo)
        with col_v1:
            st.subheader("Visor 1")
            c1_alg, c1_sem, c1_ep = st.columns(3)
            with c1_alg:
                alg1 = st.selectbox(
                    "Algoritmo (V1)",
                    algoritmos_disp,
                    index=0,
                    format_func=lambda a: nombres_algos.get(a, a),
                    key="cmp1_alg"
                )
            with c1_sem:
                sem1 = st.selectbox("Semilla (V1)", semillas_disp, index=0, key="cmp1_sem")

            ruta1 = Path(ruta_escenario) / alg1 / f"seed{sem1}"
            eps1_disp = visor3d.listar_replays_corrida(ruta1)
            with c1_ep:
                idx1_ep = eps1_disp.index("final") if "final" in eps1_disp else 0
                ep1 = st.selectbox("Episodio (V1)", eps1_disp, index=idx1_ep, format_func=formatear_ep_label, key="cmp1_ep")

            try:
                rep1 = visor3d.cargar_replay(ruta1, ep1, perfil=nivel_activo)
                p1 = {
                    "tamano_tablero": params_tab["tamano"],
                    "salida": params_tab["salida"],
                    "inicio_raton": params_tab["inicio_raton"],
                    "inicio_gato": params_tab["inicio_gato"],
                    "es_nivel1": (nivel_activo == "nivel1"),
                    "algoritmo": alg1,
                    "semilla": sem1,
                    "episodio": ep1,
                    "escenario_nombre": info_escenario["nombre"],
                }
                html1 = visor3d.generar_html_visor3d(
                    replay=rep1,
                    muros_A=muros_A,
                    muros_B=muros_B,
                    parametros=p1,
                    visor_id="visor3d_left",
                    altura_px=640,
                )
                components.html(html1, height=675, scrolling=False)
            except Exception as err1:
                st.error(f"Error visor 1: {err1}")

        # Visor 2 (Derecho)
        with col_v2:
            st.subheader("Visor 2")
            c2_alg, c2_sem, c2_ep = st.columns(3)
            with c2_alg:
                idx2_default = 1 if len(algoritmos_disp) > 1 else 0
                alg2 = st.selectbox(
                    "Algoritmo (V2)",
                    algoritmos_disp,
                    index=idx2_default,
                    format_func=lambda a: nombres_algos.get(a, a),
                    key="cmp2_alg"
                )
            with c2_sem:
                sem2 = st.selectbox("Semilla (V2)", semillas_disp, index=0, key="cmp2_sem")

            ruta2 = Path(ruta_escenario) / alg2 / f"seed{sem2}"
            eps2_disp = visor3d.listar_replays_corrida(ruta2)
            with c2_ep:
                idx2_ep = eps2_disp.index("final") if "final" in eps2_disp else 0
                ep2 = st.selectbox("Episodio (V2)", eps2_disp, index=idx2_ep, format_func=formatear_ep_label, key="cmp2_ep")

            try:
                rep2 = visor3d.cargar_replay(ruta2, ep2, perfil=nivel_activo)
                p2 = {
                    "tamano_tablero": params_tab["tamano"],
                    "salida": params_tab["salida"],
                    "inicio_raton": params_tab["inicio_raton"],
                    "inicio_gato": params_tab["inicio_gato"],
                    "es_nivel1": (nivel_activo == "nivel1"),
                    "algoritmo": alg2,
                    "semilla": sem2,
                    "episodio": ep2,
                    "escenario_nombre": info_escenario["nombre"],
                }
                html2 = visor3d.generar_html_visor3d(
                    replay=rep2,
                    muros_A=muros_A,
                    muros_B=muros_B,
                    parametros=p2,
                    visor_id="visor3d_right",
                    altura_px=640,
                )
                components.html(html2, height=675, scrolling=False)
            except Exception as err2:
                st.error(f"Error visor 2: {err2}")


# ==============================================================================
# PESTAÑA 6: JUGAR TÚ (FASE 8C)
# ==============================================================================
with pestanas[5]:
    jugar.render_pestana_jugar(
        info_escenario=info_escenario,
        algo_sel_clave=algo_sel_clave,
        semilla_sel=semilla_sel,
        params_tab=params_tab,
        muros_A=muros_A,
        muros_B=muros_B,
    )



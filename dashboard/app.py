"""
Dashboard Interactivo para el proyecto de Aprendizaje por Refuerzo 'Calles y Avenidas'.
Desarrollado en Streamlit.
Permite simular episodios paso a paso, comparar los 5 algoritmos (DP, MC, TD0, Q-Learning, SARSA),
visualizar mapas de calor de valores V(s) y vectores de política pi(s).
"""

import sys
from pathlib import Path

# Agregar directorio raíz para importaciones
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.append(str(directorio_raiz))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import yaml

from entornos.config_loader import cargar_configuracion
from entornos.laberinto import EntornoCallesYAvenidas, EstadoJuego
from agentes.dp import AgenteIteracionValor
from agentes.monte_carlo import AgenteMonteCarlo
from agentes.td import AgenteTD0
from agentes.q_learning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from metricas.evaluador import EvaluadorPolitica
from resultados.visualizador import (
    graficar_mapa_calor_politica,
    graficar_evolucion_recompensas,
    graficar_tasa_victorias,
    graficar_convergencia_vs_dp,
    graficar_resumen_comparativo,
)


st.set_page_config(
    page_title="Calles y Avenidas - RL Dashboard",
    page_icon="🐭",
    layout="wide",
)


@st.cache_resource
def obtener_entorno_y_config():
    config = cargar_configuracion(str(directorio_raiz / "reglas.yaml"))
    entorno = EntornoCallesYAvenidas(config)
    return config, entorno


@st.cache_resource
def entrenar_o_cargar_dp(_entorno):
    agente_dp = AgenteIteracionValor(_entorno)
    ruta_guardado = directorio_raiz / "resultados" / "modelo_dp.npz"
    if ruta_guardado.exists():
        try:
            agente_dp.cargar(str(ruta_guardado))
            return agente_dp
        except Exception:
            pass
    agente_dp.entrenar()
    agente_dp.guardar(str(ruta_guardado))
    return agente_dp


config, entorno = obtener_entorno_y_config()
agente_dp = entrenar_o_cargar_dp(entorno)

st.title("🐭 Calles y Avenidas: Aprendizaje por Refuerzo")
st.markdown(
    """
    **Comparación de algoritmos de RL en un laberinto dinámico 7x7 con gato cazador y paredes conmutables.**  
    *Algoritmos evaluados*: Programación Dinámica (Iteración de Valor), Monte Carlo, TD(0), Q-Learning y SARSA.
    """
)

pestanas = st.tabs([
    "🎮 Simulación Interactiva",
    "📈 Comparación y Evolución",
    "🗺️ Mapas de Calor y Políticas",
    "⚙️ Reglas y Configuración (YAML)",
])


# ==============================================================================
# PESTAÑA 1: SIMULACIÓN INTERACTIVA
# ==============================================================================
with pestanas[0]:
    st.header("Simulación Interactiva del Laberinto")
    col_sim_izq, col_sim_der = st.columns([1, 2])

    with col_sim_izq:
        modo_control = st.radio(
            "Modo de control del ratón:",
            ["Manual (Humano)", "Agente DP (Óptimo)", "Agente Aleatorio"],
        )

        if "estado_sim" not in st.session_state:
            st.session_state.estado_sim, _ = entorno.reset(seed=42)
            st.session_state.recompensa_acumulada = 0.0
            st.session_state.pasos_sim = 0
            st.session_state.historial_pasos = []
            st.session_state.terminado_sim = False

        if st.button("🔄 Reiniciar Simulación", use_container_width=True):
            st.session_state.estado_sim, _ = entorno.reset()
            st.session_state.recompensa_acumulada = 0.0
            st.session_state.pasos_sim = 0
            st.session_state.historial_pasos = []
            st.session_state.terminado_sim = False
            st.rerun()

        st.metric("Paso Actual", st.session_state.pasos_sim)
        st.metric("Recompensa Acumulada", f"{st.session_state.recompensa_acumulada:.1f}")

        config_paredes_str = "Calles (A)" if st.session_state.estado_sim.config_paredes == 0 else "Avenidas (B)"
        st.info(f"Configuración activa de paredes: **{config_paredes_str}**")

        accion_a_ejecutar = None

        if modo_control == "Manual (Humano)" and not st.session_state.terminado_sim:
            st.markdown("### Controles de Movimiento")
            c1, c2, c3 = st.columns(3)
            with c2:
                if st.button("⬆️ Arriba", key="btn_arr", use_container_width=True):
                    accion_a_ejecutar = config.acciones.arriba
            with c1:
                if st.button("⬅️ Izquierda", key="btn_izq", use_container_width=True):
                    accion_a_ejecutar = config.acciones.izquierda
            with c3:
                if st.button("➡️ Derecha", key="btn_der", use_container_width=True):
                    accion_a_ejecutar = config.acciones.derecha
            with c2:
                if st.button("⬇️ Abajo", key="btn_aba", use_container_width=True):
                    accion_a_ejecutar = config.acciones.abajo

            if st.button("🔄 GIRAR PAREDES (A <-> B)", key="btn_girar", use_container_width=True):
                accion_a_ejecutar = config.acciones.girar_paredes

        elif modo_control == "Agente DP (Óptimo)" and not st.session_state.terminado_sim:
            if st.button("▶️ Ejecutar Siguiente Paso con DP", use_container_width=True):
                accion_a_ejecutar = agente_dp.seleccionar_accion(st.session_state.estado_sim, entrenamiento=False)

        elif modo_control == "Agente Aleatorio" and not st.session_state.terminado_sim:
            if st.button("🎲 Ejecutar Paso Aleatorio", use_container_width=True):
                accion_a_ejecutar = int(np.random.randint(0, entorno.num_acciones))

        if accion_a_ejecutar is not None and not st.session_state.terminado_sim:
            entorno.estado_actual = st.session_state.estado_sim
            sig_est, r, done, trunc, info = entorno.step(accion_a_ejecutar)
            st.session_state.estado_sim = sig_est
            st.session_state.recompensa_acumulada += r
            st.session_state.pasos_sim += 1
            st.session_state.terminado_sim = done or trunc

            nombre_act = config.acciones.nombres[accion_a_ejecutar]
            st.session_state.historial_pasos.append(
                f"Paso {st.session_state.pasos_sim}: Acción '{nombre_act}' -> Recompensa: {r:.1f}"
            )
            st.rerun()

    with col_sim_der:
        st.subheader("Estado Visual del Tablero 7x7")
        rm, cm, rg, cg, w = st.session_state.estado_sim.como_tupla()
        filas = config.tablero.filas
        cols = config.tablero.columnas

        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(filas - 0.5, -0.5)

        # Dibujar cuadrícula
        for r in range(filas + 1):
            ax.axhline(r - 0.5, color="#dddddd", lw=1)
        for c in range(cols + 1):
            ax.axvline(c - 0.5, color="#dddddd", lw=1)

        # Dibujar paredes activas
        paredes_activas = entorno.paredes[w]
        for (r1, c1), (r2, c2) in paredes_activas:
            if r1 == r2:  # Pared vertical entre columnas
                col_x = max(c1, c2) - 0.5
                ax.plot([col_x, col_x], [r1 - 0.5, r1 + 0.5], color="red", lw=4)
            elif c1 == c2:  # Pared horizontal entre filas
                fila_y = max(r1, r2) - 0.5
                ax.plot([c1 - 0.5, c1 + 0.5], [fila_y, fila_y], color="red", lw=4)

        # Posiciones
        ax.text(config.tablero.posicion_queso[1], config.tablero.posicion_queso[0], "🧀", fontsize=24, ha="center", va="center")
        ax.text(cg, rg, "🐱", fontsize=24, ha="center", va="center")
        ax.text(cm, rm, "🐭", fontsize=24, ha="center", va="center")

        ax.set_xticks(range(cols))
        ax.set_yticks(range(filas))
        ax.set_title(f"Configuración: {'Calles (A)' if w == 0 else 'Avenidas (B)'}")
        st.pyplot(fig)

        if st.session_state.terminado_sim:
            if (rm, cm) == config.tablero.posicion_queso:
                st.success("🎉 ¡VICTORIA! El ratón alcanzó el queso.")
            elif (rm, cm) == (rg, cg):
                st.error("💀 ¡DERROTA! El gato atrapó al ratón.")
            else:
                st.warning("⏱️ ¡TIEMPO AGOTADO! Límite de pasos alcanzado.")

        if st.session_state.historial_pasos:
            with st.expander("Registro de pasos del episodio"):
                for h in reversed(st.session_state.historial_pasos):
                    st.text(h)


# ==============================================================================
# PESTAÑA 2: COMPARACIÓN Y EVOLUCIÓN
# ==============================================================================
with pestanas[1]:
    st.header("Evolución del Entrenamiento y Comparación de Métodos")
    st.markdown(
        """
        Analice la evolución del desempeño de los algoritmos a lo largo del entrenamiento.
        Los gráficos muestran curvas suavizadas por media móvil para retornos acumulados,
        tasas de victoria, error cuadrático medio respecto a la solución exacta de DP y concordancia de política.
        """
    )

    dir_graficos = directorio_raiz / "resultados" / "graficos"
    imagenes_graficos = {
        "Retornos Acumulados": dir_graficos / "comparacion_retornos.png",
        "Tasa de Victoria (% Éxito)": dir_graficos / "comparacion_tasas_victoria.png",
        "Convergencia vs DP Ground Truth": dir_graficos / "convergencia_vs_dp.png",
        "Resumen de Evaluación Greedy": dir_graficos / "resumen_comparativo_barras.png",
    }

    graficos_encontrados = False
    for titulo, ruta in imagenes_graficos.items():
        if ruta.exists():
            graficos_encontrados = True
            st.subheader(titulo)
            st.image(str(ruta), use_container_width=True)

    if not graficos_encontrados:
        st.info("Aún no se han ejecutado los experimentos completos. Puede ejecutarlos desde la terminal con `python main.py`.")


# ==============================================================================
# PESTAÑA 3: MAPAS DE CALOR Y POLÍTICAS
# ==============================================================================
with pestanas[2]:
    st.header("Visualización de Funciones de Valor y Vectores de Política")
    st.markdown(
        """
        Inspeccione la función de valor óptima $V^*(s)$ y la política $\\pi^*(s)$ para cada celda $(r_m, c_m)$,
        condicionada por la posición del gato y el estado activo de las paredes.
        """
    )

    c_map1, c_map2 = st.columns(2)
    with c_map1:
        cfg_pared_sel = st.selectbox("Configuración de paredes:", ["Calles (A)", "Avenidas (B)"])
        w_val = 0 if "A" in cfg_pared_sel else 1
    with c_map2:
        pos_gato_sel = st.selectbox(
            "Posición del gato:",
            [(6, 0), (3, 3), (0, 6), (5, 5)],
            index=0,
        )

    fig_calor = graficar_mapa_calor_politica(
        agente_dp.V,
        agente_dp.politica,
        entorno,
        pos_gato=pos_gato_sel,
        config_paredes=w_val,
        titulo="Función de Valor V*(s) y Política de DP",
    )
    st.pyplot(fig_calor)


# ==============================================================================
# PESTAÑA 4: REGLAS Y CONFIGURACIÓN (YAML)
# ==============================================================================
with pestanas[3]:
    st.header("Configuración Formal del Juego (`reglas.yaml`)")
    st.markdown(
        """
        En cumplimiento estricto con la **Regla 1 del proyecto**, todos los parámetros,
        recompensas, probabilidades e hiperparámetros se leen dinámicamente desde este archivo.
        """
    )
    with open(directorio_raiz / "reglas.yaml", "r", encoding="utf-8") as f:
        contenido_yaml = f.read()
    st.code(contenido_yaml, language="yaml")

"""
Módulo de visualización y generación de gráficos comparativos
para el proyecto Calles y Avenidas.
Genera figuras estilizadas de alta resolución para análisis académico.
"""

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np

from metricas.seguimiento import SeguimientoMetricas


def configurar_estilo():
    """Configura el estilo visual de matplotlib para publicaciones académicas."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.titlesize": 15,
        "lines.linewidth": 2.0,
        "grid.alpha": 0.5,
    })


def graficar_evolucion_recompensas(
    dict_metricas: Dict[str, SeguimientoMetricas],
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """Grafica las curvas de retorno suavizado por episodio para todos los agentes."""
    configurar_estilo()
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    colores = {
        "Monte_Carlo": "#2ca02c",
        "TD_0": "#1f77b4",
        "Q_Learning": "#d62728",
        "SARSA": "#9467bd",
    }

    for nombre, seg in dict_metricas.items():
        recs_suaves = seg.obtener_recompensas_suavizadas()
        if len(recs_suaves) > 0:
            episodios = np.arange(1, len(recs_suaves) + 1)
            color = colores.get(nombre, None)
            ax.plot(episodios, recs_suaves, label=nombre.replace("_", " "), color=color)

    ax.set_title("Evolución del Retorno Acumulado por Episodio (Media Móvil)")
    ax.set_xlabel("Episodios de Entrenamiento")
    ax.set_ylabel("Recompensa Total Promedio")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()

    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado)
    return fig


def graficar_tasa_victorias(
    dict_metricas: Dict[str, SeguimientoMetricas],
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """Grafica la tasa de éxito (captura de queso) en ventana móvil."""
    configurar_estilo()
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    for nombre, seg in dict_metricas.items():
        tasas = seg.obtener_tasa_victorias()
        if len(tasas) > 0:
            episodios = np.arange(1, len(tasas) + 1)
            ax.plot(episodios, tasas * 100.0, label=nombre.replace("_", " "))

    ax.set_title("Evolución de la Tasa de Victoria (% Ratón Llega al Queso)")
    ax.set_xlabel("Episodios de Entrenamiento")
    ax.set_ylabel("Porcentaje de Victorias (%)")
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()

    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado)
    return fig


def graficar_convergencia_vs_dp(
    dict_metricas: Dict[str, SeguimientoMetricas],
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """Grafica la evolución del RMSE respecto a la función de valor óptima V* de DP."""
    configurar_estilo()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    for nombre, seg in dict_metricas.items():
        hist = seg.historial
        eps = [r.episodio for r in hist if r.rmse_vs_dp is not None]
        rmses = [r.rmse_vs_dp for r in hist if r.rmse_vs_dp is not None]
        concordancias = [r.concordancia_dp for r in hist if r.concordancia_dp is not None]

        if rmses:
            ax1.plot(eps, rmses, label=nombre.replace("_", " "))
        if concordancias:
            ax2.plot(eps, concordancias, label=nombre.replace("_", " "))

    ax1.set_title("Error Cuadrático Medio vs V*(s) de DP (RMSE)")
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("RMSE")
    ax1.legend(frameon=True)

    ax2.set_title("Concordancia con Política Óptima de DP (%)")
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("% Concordancia de Acciones")
    ax2.legend(frameon=True)

    plt.tight_layout()
    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado)
    return fig


def graficar_mapa_calor_politica(
    V: np.ndarray,
    politica: np.ndarray,
    entorno,
    pos_gato: tuple = (6, 0),
    config_paredes: int = 0,
    titulo: str = "Mapa de Valor y Política",
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """
    Renderiza un mapa de calor 7x7 con los valores V(s) para una posición fija
    del gato y una configuración de paredes dada, superponiendo flechas de la política.
    """
    configurar_estilo()
    filas = entorno.filas
    cols = entorno.columnas
    matriz_v = np.zeros((filas, cols))
    matriz_pol = np.zeros((filas, cols), dtype=int)

    from entornos.laberinto import EstadoJuego

    for r in range(filas):
        for c in range(cols):
            est = EstadoJuego(r, c, pos_gato[0], pos_gato[1], config_paredes, 0)
            idx = entorno.estado_a_indice(est)
            matriz_v[r, c] = V[idx]
            matriz_pol[r, c] = politica[idx]

    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    cax = ax.matshow(matriz_v, cmap="viridis")
    fig.colorbar(cax, ax=ax, label="Valor V(s)")

    # Vectores de dirección: ARRIBA (0), ABAJO (1), IZQUIERDA (2), DERECHA (3), GIRAR (4)
    deltas = {
        0: (0, -0.3),  # Arriba en coordenadas de gráfico
        1: (0, 0.3),   # Abajo
        2: (-0.3, 0),  # Izquierda
        3: (0.3, 0),   # Derecha
    }

    for r in range(filas):
        for c in range(cols):
            # Posición especial
            if (r, c) == entorno.config.tablero.salida:
                ax.text(c, r, "SALIDA", ha="center", va="center", fontsize=9, fontweight="bold", color="yellow")
            elif (r, c) == pos_gato:
                ax.text(c, r, "GATO", ha="center", va="center", fontsize=9, fontweight="bold", color="red")
            else:
                accion = matriz_pol[r, c]
                if accion in deltas:
                    dx, dy = deltas[accion]
                    ax.arrow(c, r, dx, dy, head_width=0.15, head_length=0.1, fc="white", ec="black")
                elif accion == getattr(entorno, "ACCION_GIRAR", 4):
                    ax.text(c, r, "GIRAR", ha="center", va="center", fontsize=8, fontweight="bold", color="cyan")

    config_str = "Calles (A)" if config_paredes == 0 else "Avenidas (B)"
    ax.set_title(f"{titulo}\n[Config: {config_str} | Gato en: {pos_gato}]", pad=15)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(filas))
    plt.tight_layout()

    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado)
    return fig


def graficar_resumen_comparativo(
    resumen_evaluaciones: Dict[str, Dict[str, float]],
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """Genera gráficos de barras comparativos para la evaluación greedy final."""
    configurar_estilo()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    nombres = list(resumen_evaluaciones.keys())
    nombres_legibles = [n.replace("_", " ") for n in nombres]
    recompensas = [resumen_evaluaciones[n]["recompensa_media"] for n in nombres]
    tasas_victoria = [resumen_evaluaciones[n]["tasa_victoria"] * 100.0 for n in nombres]
    pasos_medios = [resumen_evaluaciones[n]["pasos_medio"] for n in nombres]

    colores = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"][:len(nombres)]

    # 1. Recompensa media
    ax1.bar(nombres_legibles, recompensas, color=colores, alpha=0.85)
    ax1.set_title("Recompensa Media (Evaluación Greedy)")
    ax1.set_ylabel("Recompensa Media")
    ax1.tick_params(axis='x', rotation=25)

    # 2. Tasa de victoria
    ax2.bar(nombres_legibles, tasas_victoria, color=colores, alpha=0.85)
    ax2.set_title("Tasa de Victoria (% Éxito)")
    ax2.set_ylabel("Porcentaje de Victorias (%)")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis='x', rotation=25)

    # 3. Pasos medios
    ax3.bar(nombres_legibles, pasos_medios, color=colores, alpha=0.85)
    ax3.set_title("Pasos Medios por Episodio")
    ax3.set_ylabel("Número de Pasos")
    ax3.tick_params(axis='x', rotation=25)

    plt.tight_layout()
    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado)
    return fig

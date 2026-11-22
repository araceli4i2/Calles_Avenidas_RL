"""
Script de simulación de partidas con política aleatoria en Calles y Avenidas.
Ejecuta 1000 episodios con política aleatoria pura, recolecta estadísticas de
desenlace (salida, captura, tiempo agotado), y genera una visualización gráfica
de una partida completa guardada en 'resultados/graficos/partida_aleatoria.png'.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def simular_partidas_aleatorias(num_partidas: int = 1000, semilla: int = 42):
    """
    Ejecuta 'num_partidas' usando una política completamente aleatoria (uniforme entre acciones válidas o globales).
    Registra frecuencias de salida, captura y tiempo agotado.
    """
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)
    rng = np.random.default_rng(semilla)

    conteo_desenlaces = {
        "salida": 0,
        "captura": 0,
        "tiempo_agotado": 0,
    }
    recompensas_totales = []
    pasos_por_partida = []
    giros_totales = 0
    choques_totales = 0

    print(f"Iniciando simulación de {num_partidas} partidas aleatorias (Semilla: {semilla})...")

    for i in range(num_partidas):
        seed_episodio = int(rng.integers(0, 10_000_000))
        estado, info = env.reset(seed=seed_episodio)
        terminado = False
        truncado = False
        recompensa_acumulada = 0.0
        pasos_ep = 0

        while not (terminado or truncado):
            # Selección uniforme entre todas las acciones posibles [0, 4]
            accion = int(rng.integers(0, env.num_acciones))
            estado, recompensa, terminado, truncado, info = env.step(accion)
            recompensa_acumulada += recompensa
            pasos_ep += 1
            if info["giro_usado"]:
                giros_totales += 1
            if info["choque"]:
                choques_totales += 1

        tipo_fin = info["tipo_de_fin"]
        if tipo_fin in conteo_desenlaces:
            conteo_desenlaces[tipo_fin] += 1
        else:
            conteo_desenlaces[tipo_fin] = 1

        recompensas_totales.append(recompensa_acumulada)
        pasos_por_partida.append(pasos_ep)

    # Cálculo de métricas agregadas
    tasa_salida = (conteo_desenlaces["salida"] / num_partidas) * 100
    tasa_captura = (conteo_desenlaces["captura"] / num_partidas) * 100
    tasa_tiempo = (conteo_desenlaces["tiempo_agotado"] / num_partidas) * 100
    pasos_medios = float(np.mean(pasos_por_partida))
    recompensa_media = float(np.mean(recompensas_totales))

    reporte = {
        "num_partidas": num_partidas,
        "semilla_base": semilla,
        "desenlaces": conteo_desenlaces,
        "porcentajes": {
            "salida_pct": tasa_salida,
            "captura_pct": tasa_captura,
            "tiempo_agotado_pct": tasa_tiempo,
        },
        "estadisticas": {
            "pasos_promedio": pasos_medios,
            "recompensa_promedio": recompensa_media,
            "giros_promedio_por_partida": giros_totales / num_partidas,
            "choques_promedio_por_partida": choques_totales / num_partidas,
        },
    }

    # Guardar reporte en resultados/
    ruta_resultados = Path(config.rutas.resultados)
    ruta_resultados.mkdir(parents=True, exist_ok=True)
    with open(ruta_resultados / "simulacion_aleatoria_1000.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("RESUMEN DE 1000 PARTIDAS CON POLÍTICA ALEATORIA")
    print("=" * 50)
    print(f"Salidas (Victorias) : {conteo_desenlaces['salida']:4d} ({tasa_salida:5.2f}%)")
    print(f"Capturas (Derrotas) : {conteo_desenlaces['captura']:4d} ({tasa_captura:5.2f}%)")
    print(f"Tiempo agotado      : {conteo_desenlaces['tiempo_agotado']:4d} ({tasa_tiempo:5.2f}%)")
    print(f"Pasos promedio      : {pasos_medios:.2f}")
    print(f"Recompensa promedio : {recompensa_media:.2f}")
    print("=" * 50)

    return reporte


def generar_partida_aleatoria_dibujada(ruta_salida: str = "resultados/graficos/partida_aleatoria.png", semilla: int = 2026):
    """
    Simula una partida individual con política aleatoria y genera un gráfico compuesto:
    - Trayectoria del ratón y del gato sobre el laberinto.
    - Historial de pasos y estado final.
    """
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)
    rng = np.random.default_rng(semilla)

    estado, info = env.reset(seed=semilla)
    historial_raton = [estado.pos_raton]
    historial_gato = [estado.pos_gato]
    acciones_tomadas = []
    mapas_vistos = [estado.mapa]

    terminado = False
    truncado = False

    while not (terminado or truncado) and len(historial_raton) < 60:
        accion = int(rng.integers(0, env.num_acciones))
        acciones_tomadas.append(accion)
        estado, recompensa, terminado, truncado, info = env.step(accion)
        historial_raton.append(estado.pos_raton)
        historial_gato.append(estado.pos_gato)
        mapas_vistos.append(estado.mapa)

    # Renderizar y guardar gráfico
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, mapa_idx, titulo in zip([ax1, ax2], [0, 1], ["Mapa A (Calles)", "Mapa B (Avenidas)"]):
        ax.set_xlim(-0.5, env.columnas - 0.5)
        ax.set_ylim(env.filas - 0.5, -0.5)
        ax.set_aspect("equal")

        # Rejilla
        for r in range(env.filas + 1):
            ax.axhline(r - 0.5, color="#efefef", linestyle=":", linewidth=0.8)
        for c in range(env.columnas + 1):
            ax.axvline(c - 0.5, color="#efefef", linestyle=":", linewidth=0.8)

        # Muros
        for (r1, c1), (r2, c2) in env.paredes[mapa_idx]:
            if r1 == r2:
                c_sep = max(c1, c2) - 0.5
                ax.plot([c_sep, c_sep], [r1 - 0.5, r1 + 0.5], color="#2b2d42", linewidth=3.5)
            else:
                r_sep = max(r1, r2) - 0.5
                ax.plot([c1 - 0.5, c1 + 0.5], [r_sep, r_sep], color="#2b2d42", linewidth=3.5)

        # Salida
        ax.scatter(env.salida[1], env.salida[0], marker="s", s=350, color="#52b788", label="Salida (Queso)", edgecolors="black", zorder=3)
        ax.set_title(titulo, fontsize=12, fontweight="bold")
        ax.set_xticks(range(env.columnas))
        ax.set_yticks(range(env.filas))

    # Dibujar la trayectoria sobre el mapa donde terminó la partida
    ax_final = ax1 if estado.mapa == 0 else ax2
    ax_otro = ax2 if estado.mapa == 0 else ax1

    raton_ys = [p[0] for p in historial_raton]
    raton_xs = [p[1] for p in historial_raton]
    gato_ys = [p[0] for p in historial_gato]
    gato_xs = [p[1] for p in historial_gato]

    # Añadir jitter visual sutil para que las trayectorias no se solapen
    jitter_r = 0.08
    ax_final.plot(np.array(raton_xs) - jitter_r, np.array(raton_ys) - jitter_r, color="#1d3557", linestyle="--", linewidth=2.0, alpha=0.7, label="Trayectoria Ratón")
    ax_final.plot(np.array(gato_xs) + jitter_r, np.array(gato_ys) + jitter_r, color="#e63946", linestyle="-.", linewidth=2.0, alpha=0.7, label="Trayectoria Gato")

    # Posiciones iniciales y finales
    ax_final.scatter(historial_raton[0][1], historial_raton[0][0], marker="^", s=250, color="#457b9d", edgecolors="black", zorder=6, label="Ratón (Inicio)")
    ax_final.scatter(historial_gato[0][1], historial_gato[0][0], marker="o", s=250, color="#f4a261", edgecolors="black", zorder=6, label="Gato (Inicio)")

    ax_final.scatter(historial_raton[-1][1], historial_raton[-1][0], marker="^", s=350, color="#1d3557", edgecolors="gold", linewidths=2.5, zorder=7, label=f"Ratón Final ({info['tipo_de_fin']})")
    ax_final.scatter(historial_gato[-1][1], historial_gato[-1][0], marker="o", s=350, color="#e63946", edgecolors="gold", linewidths=2.5, zorder=7, label="Gato Final")

    ax_final.legend(loc="upper right", fontsize=8, framealpha=0.9)
    plt.suptitle(
        f"Partida de Demostración con Política Aleatoria\n"
        f"Desenlace: {info['tipo_de_fin'].upper()} | Pasos: {info['pasos']} | "
        f"Recompensa: {recompensa} | Giros: {sum(1 for a in acciones_tomadas if a == 4)}",
        fontsize=13,
        fontweight="bold",
    )

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfico de partida aleatoria guardado en: {ruta_salida}")


if __name__ == "__main__":
    simular_partidas_aleatorias(num_partidas=1000, semilla=42)
    generar_partida_aleatoria_dibujada("resultados/graficos/partida_aleatoria.png", semilla=2026)

"""
Módulo de generación de animaciones (GIFs) para el proyecto Calles y Avenidas.
Fase 9: Visualización dinámica de trayectorias a partir de replays guardados y snapshots.

Genera:
1. GIFs de partidas codiciosas en episodios 1, 100 y final para las semillas representativas (subopt mediana).
2. GIFs lado a lado con la evolución histórica (Episodio 1 | 100 | Final) para cada algoritmo.
3. GIF comparativo directo entre Q-Learning y SARSA evaluados bajo la misma semilla de entorno,
   mostrando en cada cuadro el giro (mapa A/B), cooldown, paso y recompensa acumulada.
Garantiza pesos de archivo estrictamente menores a 10 MB optimizados mediante paleta de colores indexada.
"""

import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Backend sin interfaz gráfica
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def encontrar_semillas_representativas(
    base_dir: Union[str, Path] = "resultados/nivel0",
    metrica: str = "subopt_v_s0",
    algoritmos: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Identifica para cada algoritmo la semilla cuyo desempeño final esté más cercano a la mediana.

    Parameters:
        base_dir: Directorio raíz donde residen las corridas oficiales.
        metrica: Columna de evaluaciones.csv utilizada para calcular la mediana (por defecto subopt_v_s0).
        algoritmos: Lista de nombres de algoritmos a evaluar (por defecto qlearning, sarsa, montecarlo).

    Returns:
        Diccionario asociando cada algoritmo con su número entero de semilla representativa.
    """
    if algoritmos is None:
        algoritmos = ["qlearning", "sarsa", "montecarlo"]

    base = Path(base_dir)
    semillas_representativas: Dict[str, int] = {}

    for algo in algoritmos:
        valores_semilla: List[Tuple[int, float]] = []
        for s in range(10):
            p_eval = base / algo / f"seed{s}" / "evaluaciones.csv"
            if not p_eval.exists():
                continue
            with open(p_eval, "r", encoding="utf-8") as f:
                lector = list(csv.DictReader(f))
                if lector and metrica in lector[-1]:
                    try:
                        val = float(lector[-1][metrica])
                        valores_semilla.append((s, val))
                    except (ValueError, TypeError):
                        pass

        if not valores_semilla:
            semillas_representativas[algo] = 0
            continue

        valores = [v for _, v in valores_semilla]
        mediana = float(np.median(valores))
        # Elegir semilla con mínima distancia absoluta a la mediana
        mejor_semilla = min(valores_semilla, key=lambda item: abs(item[1] - mediana))[0]
        semillas_representativas[algo] = mejor_semilla

    return semillas_representativas


def asegurar_replay(
    carpeta_corrida: Union[str, Path],
    episodio: Union[int, str],
    config: Optional[Any] = None,
    semilla_env: int = 42,
) -> Path:
    """
    Verifica que exista el archivo de replay para el episodio especificado.
    Si falta, lo genera determinísticamente a partir del snapshot Q correspondiente.

    Parameters:
        carpeta_corrida: Ruta a la carpeta de la corrida (ej. resultados/nivel0/qlearning/seed3).
        episodio: Identificador del episodio (1, 100 o 'final').
        config: Objeto de configuración o None para cargar reglas.yaml.
        semilla_env: Semilla para el reset del entorno en la partida determinista.

    Returns:
        Ruta Path al archivo replay_ep{episodio}.json confirmado o generado.
    """
    carpeta = Path(carpeta_corrida)
    carpeta_replays = carpeta / "replays"
    carpeta_replays.mkdir(parents=True, exist_ok=True)
    ruta_replay = carpeta_replays / f"replay_ep{episodio}.json"

    if ruta_replay.exists():
        return ruta_replay

    # Generar replay desde snapshot
    carpeta_snapshots = carpeta / "snapshots"
    ruta_snapshot = carpeta_snapshots / f"snapshot_ep{episodio}.npz"
    if not ruta_snapshot.exists():
        raise FileNotFoundError(
            f"No se encontró ni replay ({ruta_replay}) ni snapshot ({ruta_snapshot}) para el ep {episodio}"
        )

    if config is None:
        config = cargar_config("reglas.yaml")

    env = CallesAvenidasEnv(config=config)
    datos_snap = np.load(ruta_snapshot)

    # Determinar política codiciosa
    if "politica" in datos_snap:
        politica = datos_snap["politica"]
    elif "Q" in datos_snap:
        politica = np.argmax(datos_snap["Q"], axis=1)
    else:
        raise KeyError(f"El snapshot {ruta_snapshot} no contiene ni 'politica' ni 'Q'")

    obs, info = env.reset(seed=semilla_env)
    nombres_accion = {0: "Arriba", 1: "Abajo", 2: "Izquierda", 3: "Derecha", 4: "Girar"}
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

        obs, r, terminado, truncado, info = env.step(accion)
        r_acum += float(r)

        trayectoria.append({
            "paso": paso,
            "raton": pos_r_prev,
            "gato": pos_g_prev,
            "mapa": mapa_prev,
            "cooldown": cd_prev,
            "accion": accion,
            "accion_nombre": nombres_accion.get(accion, str(accion)),
            "recompensa": float(r),
            "raton_sig": list(obs.pos_raton),
            "gato_sig": list(obs.pos_gato),
            "mapa_sig": int(obs.mapa),
            "choque": bool(info.get("choque", False)),
        })

    resultado_dict = {
        "episodio_origen": episodio,
        "resultado": info.get("tipo_de_fin", "desconocido"),
        "pasos_totales": paso,
        "recompensa_total": float(r_acum),
        "trayectoria": trayectoria,
    }

    with open(ruta_replay, "w", encoding="utf-8") as f:
        json.dump(resultado_dict, f, indent=2, ensure_ascii=False)

    return ruta_replay


def dibujar_tablero_en_eje(
    ax: plt.Axes,
    rm: int,
    cm: int,
    rg: int,
    cg: int,
    mapa_idx: int,
    cooldown: int,
    paso: int,
    accion_nombre: str,
    r_acum: float,
    paredes: Dict[int, Any],
    salida: Tuple[int, int] = (6, 6),
    filas: int = 7,
    columnas: int = 7,
    titulo_panel: str = "",
    resultado_final: Optional[str] = None,
    destacar_giro: bool = False,
) -> None:
    """
    Renderiza el estado del laberinto en un eje de Matplotlib con estética de alta legibilidad.
    """
    ax.clear()
    ax.set_xlim(-0.5, columnas - 0.5)
    ax.set_ylim(filas - 0.5, -0.5)  # Fila 0 arriba
    ax.set_aspect("equal")

    # Cuadrícula base tenue
    for r in range(filas + 1):
        ax.axhline(r - 0.5, color="#e2e8f0", linestyle="-", linewidth=0.7, zorder=1)
    for c in range(columnas + 1):
        ax.axvline(c - 0.5, color="#e2e8f0", linestyle="-", linewidth=0.7, zorder=1)

    # Color distintivo de muros según Mapa A o B
    # Mapa A: Azul marino sobrio (#1d3557)
    # Mapa B: Rojo ladrillo (#c1121f)
    nombre_mapa = "A" if mapa_idx == 0 else "B"
    color_muros = "#1d3557" if mapa_idx == 0 else "#c1121f"
    ancho_muros = 3.6

    # Fondo suave para distinguir el mapa activo
    color_fondo_mapa = "#f8fafd" if mapa_idx == 0 else "#fff8f8"
    ax.set_facecolor(color_fondo_mapa)

    # Muros del mapa activo
    if mapa_idx in paredes:
        for (r1, c1), (r2, c2) in paredes[mapa_idx]:
            if r1 == r2:  # Muro vertical
                c_sep = max(c1, c2) - 0.5
                ax.plot(
                    [c_sep, c_sep],
                    [r1 - 0.5, r1 + 0.5],
                    color=color_muros,
                    linewidth=ancho_muros,
                    solid_capstyle="round",
                    zorder=3,
                )
            else:  # Muro horizontal
                r_sep = max(r1, r2) - 0.5
                ax.plot(
                    [c1 - 0.5, c1 + 0.5],
                    [r_sep, r_sep],
                    color=color_muros,
                    linewidth=ancho_muros,
                    solid_capstyle="round",
                    zorder=3,
                )

    # Casilla de Salida (Queso)
    ax.scatter(
        salida[1],
        salida[0],
        marker="s",
        s=340,
        color="#2a9d8f",
        edgecolors="#264653",
        linewidths=1.5,
        label="Salida (6,6)",
        zorder=4,
    )
    ax.text(
        salida[1],
        salida[0],
        "S",
        fontsize=10,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=5,
    )

    # Gato
    ax.scatter(
        cg,
        rg,
        marker="o",
        s=320,
        color="#e63946",
        edgecolors="#67000d",
        linewidths=1.5,
        label="Gato",
        zorder=6,
    )
    ax.text(
        cg,
        rg,
        "G",
        fontsize=10,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=7,
    )

    # Ratón
    es_choque = (rm == rg and cm == cg)
    es_salida = (rm == salida[0] and cm == salida[1])

    if es_choque:
        # Colisión / Captura
        ax.scatter(
            cm,
            rm,
            marker="X",
            s=500,
            color="#d00000",
            edgecolors="#67000d",
            linewidths=2.5,
            zorder=8,
        )
    elif es_salida:
        # Victoria
        ax.scatter(
            cm,
            rm,
            marker="*",
            s=650,
            color="#ffd166",
            edgecolors="#06d6a0",
            linewidths=2.0,
            zorder=8,
        )
    else:
        ax.scatter(
            cm,
            rm,
            marker="^",
            s=280,
            color="#0077b6",
            edgecolors="#03045e",
            linewidths=1.5,
            label="Ratón",
            zorder=8,
        )
        ax.text(
            cm,
            rm + 0.05,
            "R",
            fontsize=9,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=9,
        )

    # Ajuste de ticks y etiquetas
    ax.set_xticks(range(columnas))
    ax.set_yticks(range(filas))
    ax.tick_params(labelsize=8, length=2)

    # Encabezado del panel
    badge_mapa = f"Mapa {nombre_mapa}"
    color_badge = "#0077b6" if mapa_idx == 0 else "#c1121f"
    cd_str = f"Cooldown: {cooldown}" if cooldown > 0 else "Cooldown: 0 (Listo)"

    if titulo_panel:
        ax.set_title(
            f"{titulo_panel}\n[{badge_mapa}] | {cd_str} | Paso: {paso:2d}",
            fontsize=10.5,
            fontweight="bold",
            color=color_badge if destacar_giro else "#1a202c",
            pad=6,
        )
    else:
        ax.set_title(
            f"[{badge_mapa}]  |  {cd_str}  |  Paso: {paso:2d}",
            fontsize=10.5,
            fontweight="bold",
            color=color_badge if destacar_giro else "#1a202c",
            pad=6,
        )

    # Pie informativo de paso y recompensa
    str_accion = f"Acción: {accion_nombre}" if accion_nombre else "Inicio"
    str_rew = f"R. Acum: {r_acum:+.1f}"
    
    if resultado_final:
        if "salida" in resultado_final.lower():
            txt_res = f"★ ¡SALIDA CON ÉXITO! (+100) ★ | {str_rew}"
            ax.set_xlabel(txt_res, fontsize=9.5, fontweight="bold", color="#2a9d8f")
        elif "captura" in resultado_final.lower():
            txt_res = f"✖ ¡CAPTURADO POR GATO! (-100) ✖ | {str_rew}"
            ax.set_xlabel(txt_res, fontsize=9.5, fontweight="bold", color="#e63946")
        else:
            txt_res = f"Fin: {resultado_final} | {str_rew}"
            ax.set_xlabel(txt_res, fontsize=9.5, fontweight="bold", color="#4a5568")
    else:
        ax.set_xlabel(f"{str_accion}  |  {str_rew}", fontsize=9.0, color="#2d3748")


def obtener_cooldown_paso(traj: List[Dict[str, Any]], indice: int, config: Any = None) -> int:
    """Retorna el cooldown resultante tras el paso en índice `indice` (0-indexed)."""
    if not traj:
        return 0
    if indice < 0:
        return int(traj[0].get("cooldown", 0))
    if indice + 1 < len(traj):
        return int(traj[indice + 1].get("cooldown", 0))
    paso = traj[min(indice, len(traj) - 1)]
    if paso.get("accion_nombre", "").lower() == "girar":
        return int(getattr(getattr(config, "giro", None), "cooldown", 4))
    return max(0, int(paso.get("cooldown", 0)) - 1)


def figura_a_imagen_pil(fig: plt.Figure) -> Image.Image:
    """Convierte una figura Matplotlib a una imagen PIL Image optimizada."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf)
    # Convertir a RGB y cuantizar a paleta indexada para GIF ligero
    img_rgb = img.convert("RGB")
    img_p = img_rgb.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    return img_p


def generar_gif_partida(
    ruta_replay: Union[str, Path],
    ruta_gif: Union[str, Path],
    fps: float = 2.5,
    titulo: str = "",
    config: Optional[Any] = None,
    duracion_final_ms: int = 1500,
) -> Path:
    """
    Genera un GIF animado de una única partida codiciosa a partir de su archivo replay JSON.

    Parameters:
        ruta_replay: Ruta al archivo replay_ep*.json.
        ruta_gif: Ruta de salida para el archivo .gif.
        fps: Cuadros por segundo (velocidad de animación).
        titulo: Título visible en la parte superior.
        config: Configuración del entorno o None.
        duracion_final_ms: Milisegundos de pausa en el cuadro final antes de reiniciar el bucle.

    Returns:
        Ruta Path al archivo GIF generado.
    """
    ruta_replay = Path(ruta_replay)
    ruta_gif = Path(ruta_gif)
    ruta_gif.parent.mkdir(parents=True, exist_ok=True)

    with open(ruta_replay, "r", encoding="utf-8") as f:
        datos = json.load(f)

    if config is None:
        config = cargar_config("reglas.yaml")

    env = CallesAvenidasEnv(config=config)
    paredes = {0: env.paredes[0], 1: env.paredes[1]}

    trayectoria = datos.get("trayectoria", [])
    resultado = datos.get("resultado", "desconocido")

    if not trayectoria:
        raise ValueError(f"El replay {ruta_replay} no contiene pasos en su trayectoria.")

    fig, ax = plt.subplots(figsize=(5.5, 6.0))
    cuadros: List[Image.Image] = []
    duraciones: List[int] = []
    duracion_paso_ms = int(1000.0 / fps)

    # Cuadro 0: Estado inicial antes del primer paso
    paso0 = trayectoria[0]
    dibujar_tablero_en_eje(
        ax=ax,
        rm=paso0["raton"][0],
        cm=paso0["raton"][1],
        rg=paso0["gato"][0],
        cg=paso0["gato"][1],
        mapa_idx=paso0["mapa"],
        cooldown=paso0["cooldown"],
        paso=0,
        accion_nombre="Inicio (Reset)",
        r_acum=0.0,
        paredes=paredes,
        salida=env.salida,
        titulo_panel=titulo,
    )
    cuadros.append(figura_a_imagen_pil(fig))
    duraciones.append(duracion_paso_ms)

    # Cuadros de cada transición
    r_acum = 0.0
    num_pasos = len(trayectoria)
    for i, paso in enumerate(trayectoria):
        r_acum += float(paso["recompensa"])
        es_ultimo = (i == num_pasos - 1)
        res_fin = resultado if es_ultimo else None
        giro_activo = (paso["accion_nombre"].lower() == "girar")

        # Al completarse el paso, ratón y gato están en sus posiciones resultantes
        rm_disp = paso["raton_sig"][0]
        cm_disp = paso["raton_sig"][1]
        rg_disp = paso["gato_sig"][0]
        cg_disp = paso["gato_sig"][1]
        mapa_disp = paso["mapa_sig"]
        cd_disp = obtener_cooldown_paso(trayectoria, i, config)

        dibujar_tablero_en_eje(
            ax=ax,
            rm=rm_disp,
            cm=cm_disp,
            rg=rg_disp,
            cg=cg_disp,
            mapa_idx=mapa_disp,
            cooldown=cd_disp,
            paso=paso["paso"],
            accion_nombre=paso["accion_nombre"],
            r_acum=r_acum,
            paredes=paredes,
            salida=env.salida,
            titulo_panel=titulo,
            resultado_final=res_fin,
            destacar_giro=giro_activo,
        )
        cuadros.append(figura_a_imagen_pil(fig))
        duraciones.append(duracion_final_ms if es_ultimo else duracion_paso_ms)

    plt.close(fig)

    # Guardar GIF optimizado con Pillow
    cuadros[0].save(
        ruta_gif,
        save_all=True,
        append_images=cuadros[1:],
        duration=duraciones,
        loop=0,
        optimize=True,
    )

    peso_mb = ruta_gif.stat().st_size / (1024 * 1024)
    if peso_mb >= 10.0:
        raise ValueError(f"El GIF generado supera 10 MB: {peso_mb:.2f} MB en {ruta_gif}")

    return ruta_gif


def generar_gif_evolucion_lado_a_lado(
    replays_dict: Dict[Union[int, str], Union[str, Path]],
    ruta_gif: Union[str, Path],
    fps: float = 2.5,
    titulo_general: str = "",
    config: Optional[Any] = None,
    duracion_final_ms: int = 1500,
) -> Path:
    """
    Genera un GIF comparativo lado a lado con 3 columnas mostrando la evolución de un algoritmo:
    Episodio 1 (Exploración) | Episodio 100 (Transición) | Episodio Final (Convergencia greedy).

    Las partidas de menor duración se congelan en su estado final con su resultado visible,
    mientras las más largas continúan hasta concluir de forma sincronizada.
    """
    ruta_gif = Path(ruta_gif)
    ruta_gif.parent.mkdir(parents=True, exist_ok=True)

    if config is None:
        config = cargar_config("reglas.yaml")

    env = CallesAvenidasEnv(config=config)
    paredes = {0: env.paredes[0], 1: env.paredes[1]}

    claves_hitos = [1, 100, "final"]
    nombres_hitos = {
        1: "Episodio 1\n(política casi sin entrenar)",
        100: "Episodio 100\n(política casi sin entrenar)",
        "final": "Episodio Final",
    }

    datos_hitos: Dict[Union[int, str], Dict[str, Any]] = {}
    for h in claves_hitos:
        p_rep = Path(replays_dict[h])
        with open(p_rep, "r", encoding="utf-8") as f:
            datos_hitos[h] = json.load(f)

    max_pasos = max(len(datos_hitos[h].get("trayectoria", [])) for h in claves_hitos)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.8))
    cuadros: List[Image.Image] = []
    duraciones: List[int] = []
    duracion_paso_ms = int(1000.0 / fps)

    # Frame t desde 0 (inicio) hasta max_pasos
    for t in range(max_pasos + 1):
        es_ultimo = (t == max_pasos)

        for col, h in enumerate(claves_hitos):
            ax = axes[col]
            traj = datos_hitos[h].get("trayectoria", [])
            res_tot = datos_hitos[h].get("resultado", "desconocido")
            len_traj = len(traj)

            if t == 0:
                # Frame inicial
                p0 = traj[0]
                dibujar_tablero_en_eje(
                    ax=ax,
                    rm=p0["raton"][0],
                    cm=p0["raton"][1],
                    rg=p0["gato"][0],
                    cg=p0["gato"][1],
                    mapa_idx=p0["mapa"],
                    cooldown=p0["cooldown"],
                    paso=0,
                    accion_nombre="Inicio",
                    r_acum=0.0,
                    paredes=paredes,
                    salida=env.salida,
                    titulo_panel=nombres_hitos[h],
                )
            elif t <= len_traj:
                # Paso t
                paso_t = traj[t - 1]
                r_acum_t = sum(float(p["recompensa"]) for p in traj[:t])
                es_fin_t = (t == len_traj)
                giro = (paso_t["accion_nombre"].lower() == "girar")

                rm = paso_t["raton_sig"][0]
                cm = paso_t["raton_sig"][1]
                rg = paso_t["gato_sig"][0]
                cg = paso_t["gato_sig"][1]
                mapa_idx = paso_t["mapa_sig"]
                cd = obtener_cooldown_paso(traj, t - 1, config)

                dibujar_tablero_en_eje(
                    ax=ax,
                    rm=rm,
                    cm=cm,
                    rg=rg,
                    cg=cg,
                    mapa_idx=mapa_idx,
                    cooldown=cd,
                    paso=t,
                    accion_nombre=paso_t["accion_nombre"],
                    r_acum=r_acum_t,
                    paredes=paredes,
                    salida=env.salida,
                    titulo_panel=nombres_hitos[h],
                    resultado_final=res_tot if es_fin_t else None,
                    destacar_giro=giro,
                )
            else:
                # Ya terminó: congelar en el último paso
                paso_ult = traj[-1]
                r_acum_tot = sum(float(p["recompensa"]) for p in traj)
                rm = paso_ult["raton_sig"][0]
                cm = paso_ult["raton_sig"][1]
                rg = paso_ult["gato_sig"][0]
                cg = paso_ult["gato_sig"][1]
                mapa_idx = paso_ult["mapa_sig"]
                cd = max(0, paso_ult["cooldown"] - 1)

                dibujar_tablero_en_eje(
                    ax=ax,
                    rm=rm,
                    cm=cm,
                    rg=rg,
                    cg=cg,
                    mapa_idx=mapa_idx,
                    cooldown=cd,
                    paso=len_traj,
                    accion_nombre=f"Completado en paso {len_traj}",
                    r_acum=r_acum_tot,
                    paredes=paredes,
                    salida=env.salida,
                    titulo_panel=f"{nombres_hitos[h]} [Finalizado]",
                    resultado_final=res_tot,
                )

        if titulo_general:
            fig.suptitle(titulo_general, fontsize=13, fontweight="bold", y=0.98)

        cuadros.append(figura_a_imagen_pil(fig))
        duraciones.append(duracion_final_ms if es_ultimo else duracion_paso_ms)

    plt.close(fig)

    cuadros[0].save(
        ruta_gif,
        save_all=True,
        append_images=cuadros[1:],
        duration=duraciones,
        loop=0,
        optimize=True,
    )

    peso_mb = ruta_gif.stat().st_size / (1024 * 1024)
    if peso_mb >= 10.0:
        raise ValueError(f"El GIF supera 10 MB: {peso_mb:.2f} MB en {ruta_gif}")

    return ruta_gif


def generar_gif_comparativo(
    ruta_replay_ql: Union[str, Path],
    ruta_replay_sarsa: Union[str, Path],
    ruta_gif: Union[str, Path],
    fps: float = 2.5,
    titulo_general: str = "Comparativa Greedy: Q-Learning vs SARSA",
    subtitulo_disclaimer: str = "Ilustración de una partida (semilla de entorno 42; semillas de entrenamiento: QL seed3, SARSA seed0). No es evidencia estadística",
    config: Optional[Any] = None,
    duracion_final_ms: int = 1500,
) -> Path:
    """
    Genera un GIF animado comparativo lado a lado entre Q-Learning y SARSA
    evaluados bajo la misma semilla de entorno.

    Muestra de forma explícita en cada cuadro:
    - Rótulo obligatorio indicando que es ilustración de una única partida y no evidencia estadística.
    - Estado de giro de paredes (Mapa A / B)
    - Cooldown restante
    - Paso actual
    - Recompensa acumulada
    """
    ruta_gif = Path(ruta_gif)
    ruta_gif.parent.mkdir(parents=True, exist_ok=True)

    if config is None:
        config = cargar_config("reglas.yaml")

    env = CallesAvenidasEnv(config=config)
    paredes = {0: env.paredes[0], 1: env.paredes[1]}

    with open(ruta_replay_ql, "r", encoding="utf-8") as f:
        d_ql = json.load(f)
    with open(ruta_replay_sarsa, "r", encoding="utf-8") as f:
        d_sa = json.load(f)

    traj_ql = d_ql.get("trayectoria", [])
    traj_sa = d_sa.get("trayectoria", [])
    res_ql = d_ql.get("resultado", "desconocido")
    res_sa = d_sa.get("resultado", "desconocido")

    max_pasos = max(len(traj_ql), len(traj_sa))

    fig, (ax_ql, ax_sa) = plt.subplots(1, 2, figsize=(11.5, 6.2))
    cuadros: List[Image.Image] = []
    duraciones: List[int] = []
    duracion_paso_ms = int(1000.0 / fps)

    for t in range(max_pasos + 1):
        es_ultimo = (t == max_pasos)

        # Panel 1: Q-Learning
        if t == 0:
            p0 = traj_ql[0]
            dibujar_tablero_en_eje(
                ax=ax_ql,
                rm=p0["raton"][0],
                cm=p0["raton"][1],
                rg=p0["gato"][0],
                cg=p0["gato"][1],
                mapa_idx=p0["mapa"],
                cooldown=p0["cooldown"],
                paso=0,
                accion_nombre="Inicio (Reset)",
                r_acum=0.0,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="Q-Learning (seed 3)",
            )
        elif t <= len(traj_ql):
            p = traj_ql[t - 1]
            r_acum = sum(float(x["recompensa"]) for x in traj_ql[:t])
            es_fin = (t == len(traj_ql))
            giro = (p["accion_nombre"].lower() == "girar")
            rm, cm = p["raton_sig"]
            rg, cg = p["gato_sig"]
            mapa_idx = p["mapa_sig"]
            cd = obtener_cooldown_paso(traj_ql, t - 1, config)

            dibujar_tablero_en_eje(
                ax=ax_ql,
                rm=rm,
                cm=cm,
                rg=rg,
                cg=cg,
                mapa_idx=mapa_idx,
                cooldown=cd,
                paso=t,
                accion_nombre=p["accion_nombre"],
                r_acum=r_acum,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="Q-Learning (seed 3)",
                resultado_final=res_ql if es_fin else None,
                destacar_giro=giro,
            )
        else:
            p = traj_ql[-1]
            r_acum = sum(float(x["recompensa"]) for x in traj_ql)
            rm, cm = p["raton_sig"]
            rg, cg = p["gato_sig"]
            mapa_idx = p["mapa_sig"]
            cd = max(0, p["cooldown"] - 1)

            dibujar_tablero_en_eje(
                ax=ax_ql,
                rm=rm,
                cm=cm,
                rg=rg,
                cg=cg,
                mapa_idx=mapa_idx,
                cooldown=cd,
                paso=len(traj_ql),
                accion_nombre=f"Salida en paso {len(traj_ql)}",
                r_acum=r_acum,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="Q-Learning (seed 3) [Finalizado]",
                resultado_final=res_ql,
            )

        # Panel 2: SARSA
        if t == 0:
            p0 = traj_sa[0]
            dibujar_tablero_en_eje(
                ax=ax_sa,
                rm=p0["raton"][0],
                cm=p0["raton"][1],
                rg=p0["gato"][0],
                cg=p0["gato"][1],
                mapa_idx=p0["mapa"],
                cooldown=p0["cooldown"],
                paso=0,
                accion_nombre="Inicio (Reset)",
                r_acum=0.0,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="SARSA (seed 0)",
            )
        elif t <= len(traj_sa):
            p = traj_sa[t - 1]
            r_acum = sum(float(x["recompensa"]) for x in traj_sa[:t])
            es_fin = (t == len(traj_sa))
            giro = (p["accion_nombre"].lower() == "girar")
            rm, cm = p["raton_sig"]
            rg, cg = p["gato_sig"]
            mapa_idx = p["mapa_sig"]
            cd = obtener_cooldown_paso(traj_sa, t - 1, config)

            dibujar_tablero_en_eje(
                ax=ax_sa,
                rm=rm,
                cm=cm,
                rg=rg,
                cg=cg,
                mapa_idx=mapa_idx,
                cooldown=cd,
                paso=t,
                accion_nombre=p["accion_nombre"],
                r_acum=r_acum,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="SARSA (seed 0)",
                resultado_final=res_sa if es_fin else None,
                destacar_giro=giro,
            )
        else:
            p = traj_sa[-1]
            r_acum = sum(float(x["recompensa"]) for x in traj_sa)
            rm, cm = p["raton_sig"]
            rg, cg = p["gato_sig"]
            mapa_idx = p["mapa_sig"]
            cd = max(0, p["cooldown"] - 1)

            dibujar_tablero_en_eje(
                ax=ax_sa,
                rm=rm,
                cm=cm,
                rg=rg,
                cg=cg,
                mapa_idx=mapa_idx,
                cooldown=cd,
                paso=len(traj_sa),
                accion_nombre=f"Salida en paso {len(traj_sa)}",
                r_acum=r_acum,
                paredes=paredes,
                salida=env.salida,
                titulo_panel="SARSA (seed 0) [Finalizado]",
                resultado_final=res_sa,
            )

        encabezado_completo = f"{titulo_general}\n{subtitulo_disclaimer}"
        fig.suptitle(encabezado_completo, fontsize=9.8, fontweight="bold", y=0.98, color="#1a202c")

        cuadros.append(figura_a_imagen_pil(fig))
        duraciones.append(duracion_final_ms if es_ultimo else duracion_paso_ms)

    plt.close(fig)

    cuadros[0].save(
        ruta_gif,
        save_all=True,
        append_images=cuadros[1:],
        duration=duraciones,
        loop=0,
        optimize=True,
    )

    peso_mb = ruta_gif.stat().st_size / (1024 * 1024)
    if peso_mb >= 10.0:
        raise ValueError(f"El GIF supera 10 MB: {peso_mb:.2f} MB en {ruta_gif}")

    return ruta_gif


def generar_todas_las_animaciones(
    base_resultados: Union[str, Path] = "resultados/nivel0",
    dir_salida: Union[str, Path] = "informe/animaciones",
    config_path: str = "reglas.yaml",
) -> List[Dict[str, Any]]:
    """
    Ejecuta el flujo completo de la Fase 9:
    1. Identifica las semillas representativas (subopt más cercano a la mediana).
    2. Asegura la existencia de replays en episodios 1, 100 y final.
    3. Genera los 9 GIFs individuales.
    4. Genera los 3 GIFs lado a lado (evolución ep 1 | 100 | final).
    5. Genera el GIF comparativo Q-Learning vs SARSA bajo la misma semilla de entorno.
    6. Valida que todos pesen estrictamente menos de 10 MB y reporta el inventario completo.
    """
    base = Path(base_resultados)
    salida = Path(dir_salida)
    salida.mkdir(parents=True, exist_ok=True)

    config = cargar_config(config_path)

    print("=" * 80)
    print("FASE 9: GENERACIÓN DE ANIMACIONES Y REPLAYS")
    print("=" * 80)

    # 1. Semillas representativas
    semillas = encontrar_semillas_representativas(base_dir=base, metrica="subopt_v_s0")
    print(f"Semillas representativas seleccionadas (subopt cercana a la mediana):")
    for algo, s in semillas.items():
        print(f"  - {algo}: seed{s}")

    # 2. Asegurar replays para cada semilla e hito
    replays: Dict[str, Dict[Union[int, str], Path]] = {}
    for algo, s in semillas.items():
        replays[algo] = {}
        carpeta_corrida = base / algo / f"seed{s}"
        for h in [1, 100, "final"]:
            p_rep = asegurar_replay(carpeta_corrida=carpeta_corrida, episodio=h, config=config)
            replays[algo][h] = p_rep
            print(f"  Replay verificado: {algo} seed{s} ep {h} -> {p_rep.name}")

    inventario: List[Dict[str, Any]] = []

    # 3. GIFs individuales de partidas codiciosas (3 algoritmos x 3 hitos = 9 GIFs)
    print("\nGenerando GIFs de partidas individuales...")
    nombres_algo = {"qlearning": "Q-Learning", "sarsa": "SARSA", "montecarlo": "Monte Carlo"}
    for algo, s in semillas.items():
        for h in [1, 100, "final"]:
            nombre_f = f"{algo}_ep{h}.gif"
            ruta_out = salida / nombre_f
            if str(h) in ["1", "100"]:
                tit = f"{nombres_algo[algo]} (Semilla {s}) - Ep {h}\n(política casi sin entrenar)"
            else:
                tit = f"{nombres_algo[algo]} (Semilla {s}) - Partida Greedy Ep Final"
            print(f"  -> Generando {nombre_f}...")
            generar_gif_partida(
                ruta_replay=replays[algo][h],
                ruta_gif=ruta_out,
                fps=2.5,
                titulo=tit,
                config=config,
            )
            tam_kb = ruta_out.stat().st_size / 1024.0
            tam_mb = tam_kb / 1024.0
            inventario.append({
                "archivo": nombre_f,
                "categoria": "Partida Individual",
                "algoritmo": algo,
                "episodio": str(h),
                "tamano_kb": tam_kb,
                "tamano_mb": tam_mb,
                "cumple_limite": tam_mb < 10.0,
            })

    # 4. GIFs lado a lado con evolución histórica (3 GIFs)
    print("\nGenerando GIFs lado a lado de evolución histórica...")
    for algo, s in semillas.items():
        nombre_f = f"{algo}_evolucion_lado_a_lado.gif"
        ruta_out = salida / nombre_f
        tit = f"Evolución Greedy de {nombres_algo[algo]} (Semilla {s}) - Episodios 1 | 100 | Final"
        print(f"  -> Generando {nombre_f}...")
        generar_gif_evolucion_lado_a_lado(
            replays_dict=replays[algo],
            ruta_gif=ruta_out,
            fps=2.5,
            titulo_general=tit,
            config=config,
        )
        tam_kb = ruta_out.stat().st_size / 1024.0
        tam_mb = tam_kb / 1024.0
        inventario.append({
            "archivo": nombre_f,
            "categoria": "Evolución Lado a Lado",
            "algoritmo": algo,
            "episodio": "1|100|final",
            "tamano_kb": tam_kb,
            "tamano_mb": tam_mb,
            "cumple_limite": tam_mb < 10.0,
        })

    # 5. GIF comparativo Q-Learning vs SARSA con misma semilla de entorno
    print("\nGenerando GIF comparativo Q-Learning vs SARSA (misma semilla de entorno)...")
    nombre_comp = "comparativo_qlearning_vs_sarsa.gif"
    ruta_comp = salida / nombre_comp
    print(f"  -> Generando {nombre_comp}...")
    generar_gif_comparativo(
        ruta_replay_ql=replays["qlearning"]["final"],
        ruta_replay_sarsa=replays["sarsa"]["final"],
        ruta_gif=ruta_comp,
        fps=2.5,
        titulo_general="Comparativa Greedy Final: Q-Learning vs SARSA (Misma Semilla de Entorno)",
        config=config,
    )
    tam_kb = ruta_comp.stat().st_size / 1024.0
    tam_mb = tam_kb / 1024.0
    inventario.append({
        "archivo": nombre_comp,
        "categoria": "Comparativa Directa",
        "algoritmo": "qlearning_vs_sarsa",
        "episodio": "final",
        "tamano_kb": tam_kb,
        "tamano_mb": tam_mb,
        "cumple_limite": tam_mb < 10.0,
    })

    print("\n" + "=" * 80)
    print("RESUMEN DE ARCHIVOS GIF GENERADOS EN inform/animaciones/:")
    print("=" * 80)
    print(f"{'Archivo':<36} | {'Categoría':<22} | {'Tamaño':>10} | {'< 10 MB':^9}")
    print("-" * 85)
    for item in inventario:
        cumple_str = "SÍ (OK)" if item["cumple_limite"] else "NO (EXCESO)"
        print(f"{item['archivo']:<36} | {item['categoria']:<22} | {item['tamano_kb']:>7.1f} KB | {cumple_str:^9}")
    print("-" * 85)

    return inventario


if __name__ == "__main__":
    generar_todas_las_animaciones()

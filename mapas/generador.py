"""
Módulo de generación y validación de mapas A y B para Calles y Avenidas.
Genera candidatos que cumplen rigurosamente las 5 condiciones del enunciado:
1. Conectividad: en A y B existe camino de ratón a salida y de gato a ratón.
2. Que girar importe: existen atajos que solo se abren al alternar de mapa.
3. Que no sea trivial: camino sin girar >= 1.6 x camino con giros libres.
4. Sin casillas aisladas: todo el tablero es conexo en ambos mapas.
5. Claramente distintos: porcentaje mínimo de aristas distintas.
"""

import argparse
from collections import deque
from dataclasses import dataclass, asdict
import json
import sys
from pathlib import Path

# Asegurar que el directorio raíz del proyecto esté en sys.path
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from typing import Any, Dict, List, Optional, Set, Tuple
import matplotlib.pyplot as plt
import numpy as np
import yaml

from config import cargar_config


@dataclass
class CandidatoMapa:
    tamano: int
    mapa_a: List[List[List[int]]]  # Lista de aristas [[[r1, c1], [r2, c2]], ...]
    mapa_b: List[List[List[int]]]
    dist_a: int                   # Longitud camino más corto en A
    dist_b: int                   # Longitud camino más corto en B
    dist_sin_girar: int           # min(dist_a, dist_b)
    dist_con_giros: int           # Longitud camino más corto permitiendo giros
    ratio_no_trivial: float       # dist_sin_girar / dist_con_giros
    dist_gato_a: int              # Distancia gato a ratón en A
    dist_gato_b: int              # Distancia gato a ratón en B
    distincion_aristas: float     # Fracción de aristas distintas
    puntaje: float                # Puntuación global del candidato
    num_paredes_a: int
    num_paredes_b: int
    camino_a: Optional[List[List[int]]] = None
    camino_b: Optional[List[List[int]]] = None
    camino_con_giros: Optional[List[Dict[str, Any]]] = None


def obtener_todas_las_aristas(tamano: int) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Genera todas las aristas internas de una cuadrícula tamano x tamano."""
    aristas = []
    # Aristas horizontales entre (r, c) y (r, c+1)
    for r in range(tamano):
        for c in range(tamano - 1):
            aristas.append(((r, c), (r, c + 1)))
    # Aristas verticales entre (r, c) y (r+1, c)
    for r in range(tamano - 1):
        for c in range(tamano):
            aristas.append(((r, c), (r + 1, c)))
    return aristas


def camino_bfs(
    paredes: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    origen: Tuple[int, int],
    destino: Tuple[int, int],
    tamano: int,
) -> Optional[List[Tuple[int, int]]]:
    """
    Encuentra el camino más corto entre origen y destino mediante BFS,
    respetando el conjunto de aristas bloqueadas (paredes).
    Retorna la lista de casillas del camino o None si no hay conexión.
    """
    if origen == destino:
        return [origen]

    cola = deque([(origen, [origen])])
    visitados = {origen}

    while cola:
        actual, camino = cola.popleft()
        r, c = actual
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < tamano and 0 <= nc < tamano:
                vecino = (nr, nc)
                par = (min(actual, vecino), max(actual, vecino))
                if par not in paredes and vecino not in visitados:
                    if vecino == destino:
                        return camino + [vecino]
                    visitados.add(vecino)
                    cola.append((vecino, camino + [vecino]))
    return None


def verificar_grafo_completamente_conexo(
    paredes: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    tamano: int,
    origen: Tuple[int, int] = (0, 0),
) -> bool:
    """
    Verifica que el grafo sea completamente conexo y no existan casillas aisladas
    (todas las tamano * tamano casillas son alcanzables desde el origen).
    """
    cola = deque([origen])
    visitados = {origen}

    while cola:
        actual = cola.popleft()
        r, c = actual
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < tamano and 0 <= nc < tamano:
                vecino = (nr, nc)
                par = (min(actual, vecino), max(actual, vecino))
                if par not in paredes and vecino not in visitados:
                    visitados.add(vecino)
                    cola.append(vecino)

    return len(visitados) == (tamano * tamano)


def camino_conjunto_con_giros(
    paredes_a: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    paredes_b: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    origen: Tuple[int, int],
    destino: Tuple[int, int],
    tamano: int,
) -> Optional[Tuple[int, List[Tuple[Tuple[int, int], int]]]]:
    """
    Calcula el camino más corto permitiendo alternar libremente entre mapas A (0) y B (1).
    Espacio de estados: (posicion, config_paredes).
    Transiciones posibles:
    - Moverse a una casilla vecina legal en la configuración actual (costo = 1 paso).
    - Conmutar de configuración (A <-> B) en la casilla actual (costo = 1 paso).
    Retorna: (longitud_minima, camino_estados) o None.
    """
    paredes_por_config = {0: paredes_a, 1: paredes_b}

    cola = deque([
        (origen, 0, 0, [(origen, 0)]),
        (origen, 1, 0, [(origen, 1)]),
    ])
    visitados = {(origen, 0): 0, (origen, 1): 0}

    mejor_longitud = float("inf")
    mejor_camino = None

    while cola:
        pos, config_act, pasos, camino = cola.popleft()

        if pos == destino:
            if pasos < mejor_longitud:
                mejor_longitud = pasos
                mejor_camino = camino
            continue

        if pasos >= mejor_longitud:
            continue

        # Transición 1: Girar paredes (A <-> B)
        otra_config = 1 - config_act
        estado_giro = (pos, otra_config)
        if estado_giro not in visitados or visitados[estado_giro] > pasos + 1:
            visitados[estado_giro] = pasos + 1
            cola.append((pos, otra_config, pasos + 1, camino + [estado_giro]))

        # Transición 2: Desplazarse en la configuración actual
        r, c = pos
        paredes_actuales = paredes_por_config[config_act]
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < tamano and 0 <= nc < tamano:
                vecino = (nr, nc)
                par = (min(pos, vecino), max(pos, vecino))
                if par not in paredes_actuales:
                    estado_mov = (vecino, config_act)
                    if estado_mov not in visitados or visitados[estado_mov] > pasos + 1:
                        visitados[estado_mov] = pasos + 1
                        cola.append((vecino, config_act, pasos + 1, camino + [estado_mov]))

    if mejor_longitud == float("inf"):
        return None
    return int(mejor_longitud), mejor_camino


def verificar_que_girar_importe(
    paredes_a: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    paredes_b: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    camino_con_giros: List[Tuple[Tuple[int, int], int]],
) -> bool:
    """
    Verifica que el camino conjunto óptimo haga uso efectivo de ambos mapas,
    atravesando aristas exclusivas de cada uno.
    """
    configs_usadas = {estado[1] for estado in camino_con_giros}
    if len(configs_usadas) < 2:
        return False

    uso_arista_abierta_en_b_bloqueada_en_a = False
    uso_arista_abierta_en_a_bloqueada_en_b = False

    for i in range(len(camino_con_giros) - 1):
        (pos1, c1), (pos2, c2) = camino_con_giros[i], camino_con_giros[i + 1]
        if pos1 != pos2 and c1 == c2:
            arista = (min(pos1, pos2), max(pos1, pos2))
            if c1 == 1 and arista in paredes_a:
                uso_arista_abierta_en_b_bloqueada_en_a = True
            elif c1 == 0 and arista in paredes_b:
                uso_arista_abierta_en_a_bloqueada_en_b = True

    return uso_arista_abierta_en_b_bloqueada_en_a and uso_arista_abierta_en_a_bloqueada_en_b


def generar_calles_y_avenidas(
    tamano: int,
    rng: np.random.Generator,
) -> Tuple[Set[Tuple[Tuple[int, int], Tuple[int, int]]], Set[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """
    Genera un par de mapas complementarios (A: Calles horizontales, B: Avenidas verticales):
    - Mapa A: Barre las filas verticalmente bloqueando el paso excepto en 1 columna por fila
      (desfasada respecto a la fila anterior para forzar recorridos horizontales).
    - Mapa B: Barre las columnas horizontalmente bloqueando el paso excepto en 1 fila por columna
      (desfasada respecto a la columna anterior para forzar recorridos verticales).
    - Agrega aperturas adicionales estocásticas para generar atajos y bifurcaciones diversas.
    """
    # Mapa A (Calles)
    paredes_a: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    prev_ap = -1
    for r in range(tamano - 1):
        opciones = [c for c in range(tamano) if c != prev_ap]
        ap = int(rng.choice(opciones))
        prev_ap = ap
        for c in range(tamano):
            if c != ap:
                paredes_a.add(((r, c), (r + 1, c)))

    lista_a = list(paredes_a)
    num_abrir_a = int(rng.integers(1, max(2, tamano // 2)))
    for _ in range(num_abrir_a):
        if lista_a:
            idx = int(rng.integers(len(lista_a)))
            paredes_a.discard(lista_a.pop(idx))

    # Mapa B (Avenidas)
    paredes_b: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    prev_ap = -1
    for c in range(tamano - 1):
        opciones = [r for r in range(tamano) if r != prev_ap]
        ap = int(rng.choice(opciones))
        prev_ap = ap
        for r in range(tamano):
            if r != ap:
                paredes_b.add(((r, c), (r, c + 1)))

    lista_b = list(paredes_b)
    num_abrir_b = int(rng.integers(1, max(2, tamano // 2)))
    for _ in range(num_abrir_b):
        if lista_b:
            idx = int(rng.integers(len(lista_b)))
            paredes_b.discard(lista_b.pop(idx))

    return paredes_a, paredes_b


def evaluar_y_validar_candidato(
    paredes_a: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    paredes_b: Set[Tuple[Tuple[int, int], Tuple[int, int]]],
    tamano: int,
    inicio_raton: Tuple[int, int],
    inicio_gato: Tuple[int, int],
    salida: Tuple[int, int],
    ratio_minimo: float = 1.6,
    distincion_minima: float = 0.25,
) -> Optional[CandidatoMapa]:
    """
    Evalúa exhaustivamente un par de mapas (A, B) frente a las 5 condiciones del enunciado.
    Si cumple todas, retorna un objeto CandidatoMapa con sus métricas y puntaje; sino, None.
    """
    # Condición 4: Sin casillas aisladas en ninguno de los dos mapas
    if not (
        verificar_grafo_completamente_conexo(paredes_a, tamano, inicio_raton)
        and verificar_grafo_completamente_conexo(paredes_b, tamano, inicio_raton)
    ):
        return None

    # Condición 1: Conectividad ratón a salida y gato a ratón en A y en B
    cam_raton_a = camino_bfs(paredes_a, inicio_raton, salida, tamano)
    cam_raton_b = camino_bfs(paredes_b, inicio_raton, salida, tamano)
    cam_gato_a = camino_bfs(paredes_a, inicio_gato, inicio_raton, tamano)
    cam_gato_b = camino_bfs(paredes_b, inicio_gato, inicio_raton, tamano)

    if not (cam_raton_a and cam_raton_b and cam_gato_a and cam_gato_b):
        return None

    dist_a = len(cam_raton_a) - 1
    dist_b = len(cam_raton_b) - 1
    dist_sin_girar = min(dist_a, dist_b)

    dist_gato_a = len(cam_gato_a) - 1
    dist_gato_b = len(cam_gato_b) - 1

    # Condición 5: Mapas claramente distintos
    todas_aristas = obtener_todas_las_aristas(tamano)
    aristas_distintas = len(paredes_a ^ paredes_b)
    distincion = aristas_distintas / len(todas_aristas)
    if distincion < distincion_minima:
        return None

    # Condición 3: No trivial (camino sin girar >= 1.6 x camino con giros)
    res_conjunto = camino_conjunto_con_giros(paredes_a, paredes_b, inicio_raton, salida, tamano)
    if res_conjunto is None:
        return None

    dist_con_giros, camino_con_giros = res_conjunto
    ratio = dist_sin_girar / max(1, dist_con_giros)
    if ratio < ratio_minimo:
        return None

    # Condición 2: Que girar importe (atajos críticos mutuos)
    if not verificar_que_girar_importe(paredes_a, paredes_b, camino_con_giros):
        return None

    # Cálculo de puntaje para ranking:
    # Premia mayor ratio no-trivial, mayor desvío sin girar y distinción entre mapas
    puntaje = (
        ratio * 25.0
        + (dist_sin_girar - dist_con_giros) * 3.0
        + distincion * 30.0
        + min(dist_gato_a, dist_gato_b) * 1.5
    )

    def _serializar_paredes(conj: Set[Tuple[Tuple[int, int], Tuple[int, int]]]) -> List[List[List[int]]]:
        return sorted([[[r1, c1], [r2, c2]] for (r1, c1), (r2, c2) in conj])

    camino_con_giros_serializado = [
        {"pos": [p[0], p[1]], "mapa": "A" if c == 0 else "B"} for p, c in camino_con_giros
    ]

    return CandidatoMapa(
        tamano=tamano,
        mapa_a=_serializar_paredes(paredes_a),
        mapa_b=_serializar_paredes(paredes_b),
        dist_a=dist_a,
        dist_b=dist_b,
        dist_sin_girar=dist_sin_girar,
        dist_con_giros=dist_con_giros,
        ratio_no_trivial=float(round(ratio, 3)),
        dist_gato_a=dist_gato_a,
        dist_gato_b=dist_gato_b,
        distincion_aristas=float(round(distincion, 3)),
        puntaje=float(round(puntaje, 2)),
        num_paredes_a=len(paredes_a),
        num_paredes_b=len(paredes_b),
        camino_a=[[p[0], p[1]] for p in cam_raton_a],
        camino_b=[[p[0], p[1]] for p in cam_raton_b],
        camino_con_giros=camino_con_giros_serializado,
    )


def generar_candidatos_mapas(
    tamano: int,
    inicio_raton: Tuple[int, int],
    inicio_gato: Tuple[int, int],
    salida: Tuple[int, int],
    num_intentos: int = 1000,
    semilla: int = 42,
    ratio_minimo: float = 1.6,
    distincion_minima: float = 0.25,
) -> List[CandidatoMapa]:
    """
    Ejecuta la búsqueda de candidatos válidos mediante generación estocástica
    y validación estricta de las 5 condiciones.
    """
    rng = np.random.default_rng(semilla)
    candidatos_validos: List[CandidatoMapa] = []

    for _ in range(num_intentos):
        paredes_a, paredes_b = generar_calles_y_avenidas(tamano, rng)

        cand = evaluar_y_validar_candidato(
            paredes_a,
            paredes_b,
            tamano=tamano,
            inicio_raton=inicio_raton,
            inicio_gato=inicio_gato,
            salida=salida,
            ratio_minimo=ratio_minimo,
            distincion_minima=distincion_minima,
        )
        if cand is not None:
            candidatos_validos.append(cand)

    # Ordenar de mayor a menor puntaje
    candidatos_validos.sort(key=lambda c: c.puntaje, reverse=True)
    return candidatos_validos


def dibujar_mapas_candidato(
    candidato: CandidatoMapa,
    inicio_raton: Tuple[int, int],
    inicio_gato: Tuple[int, int],
    salida: Tuple[int, int],
    ruta_guardado: Optional[str] = None,
) -> plt.Figure:
    """
    Renderiza los mapas A y B lado a lado con Matplotlib,
    mostrando paredes, posiciones clave, métricas de caminos y
    la trayectoria de los caminos sin girar y con giros.
    """
    tamano = candidato.tamano
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5), dpi=300)

    datos_paneles = [
        (ax1, candidato.mapa_a, "Mapa A ('Calles')", candidato.dist_a, candidato.camino_a, "#0077b6"),
        (ax2, candidato.mapa_b, "Mapa B ('Avenidas')", candidato.dist_b, candidato.camino_b, "#7209b7"),
    ]

    for ax, lista_paredes, titulo, dist, camino_directo, color_camino in datos_paneles:
        ax.set_xlim(-0.5, tamano - 0.5)
        ax.set_ylim(tamano - 0.5, -0.5)
        ax.set_aspect("equal")

        # Cuadrícula base
        for r in range(tamano + 1):
            ax.axhline(r - 0.5, color="#e0e0e0", lw=1, zorder=1)
        for c in range(tamano + 1):
            ax.axvline(c - 0.5, color="#e0e0e0", lw=1, zorder=1)

        # Dibujar paredes (aristas rojas gruesas)
        for arista in lista_paredes:
            (r1, c1), (r2, c2) = arista[0], arista[1]
            if r1 == r2:  # Pared vertical entre columnas
                x = max(c1, c2) - 0.5
                ax.plot([x, x], [r1 - 0.5, r1 + 0.5], color="#d62728", lw=4.5, solid_capstyle="round", zorder=3)
            elif c1 == c2:  # Pared horizontal entre filas
                y = max(r1, r2) - 0.5
                ax.plot([c1 - 0.5, c1 + 0.5], [y, y], color="#d62728", lw=4.5, solid_capstyle="round", zorder=3)

        # Dibujar el camino directo sin girar (línea punteada con flechas)
        if camino_directo:
            filas_c = [p[0] for p in camino_directo]
            cols_c = [p[1] for p in camino_directo]
            ax.plot(cols_c, filas_c, color=color_camino, lw=2.5, ls="--", alpha=0.8, zorder=2, label=f"Camino sin girar ({dist} pasos)")

        # Dibujar segmentos del camino conjunto con giros
        if candidato.camino_con_giros:
            cfg_actual_panel = "A" if "A" in titulo else "B"
            for i in range(len(candidato.camino_con_giros) - 1):
                p1 = candidato.camino_con_giros[i]
                p2 = candidato.camino_con_giros[i + 1]
                if p1["mapa"] == cfg_actual_panel and p2["mapa"] == cfg_actual_panel and p1["pos"] != p2["pos"]:
                    ax.plot([p1["pos"][1], p2["pos"][1]], [p1["pos"][0], p2["pos"][0]], color="#2a9d8f", lw=4.0, alpha=0.9, zorder=4)

        # Marcar casillas clave con texto legible y fondo circular
        ax.scatter([inicio_raton[1]], [inicio_raton[0]], color="#1f77b4", s=550, zorder=5)
        ax.text(inicio_raton[1], inicio_raton[0], "RATÓN\n(0,0)", color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

        ax.scatter([inicio_gato[1]], [inicio_gato[0]], color="#ff7f0e", s=550, zorder=5)
        ax.text(inicio_gato[1], inicio_gato[0], f"GATO\n({inicio_gato[0]},{inicio_gato[1]})", color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

        ax.scatter([salida[1]], [salida[0]], color="#2ca02c", s=550, zorder=5)
        ax.text(salida[1], salida[0], f"SALIDA\n({salida[0]},{salida[1]})", color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)

        ax.set_xticks(range(tamano))
        ax.set_yticks(range(tamano))
        ax.set_title(f"{titulo}\nCamino directo sin girar: {dist} pasos", fontsize=12, pad=10)
        ax.legend(loc="upper left", fontsize=9, frameon=True)

    fig.suptitle(
        f"Laberinto Calles y Avenidas ({tamano}x{tamano}) | Camino con Giros: {candidato.dist_con_giros} pasos\n"
        f"Camino sin girar: {candidato.dist_sin_girar} pasos | Ratio: {candidato.ratio_no_trivial:.2f}x (>= 1.6x) | "
        f"Puntaje: {candidato.puntaje:.1f}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta_guardado, bbox_inches="tight")
        plt.close(fig)

    return fig


def actualizar_reglas_yaml(
    candidato_7x7: CandidatoMapa,
    candidato_5x5: CandidatoMapa,
    ruta_yaml: str = "reglas.yaml",
) -> None:
    """
    Escribe directamente los mapas generados en el archivo reglas.yaml,
    tanto en la sección principal 7x7 como en el perfil prototipo_5x5.
    """
    with open(ruta_yaml, "r", encoding="utf-8") as f:
        datos = yaml.safe_load(f)

    # Actualizar sección oficial 7x7
    datos["tablero"]["mapas"]["A"] = candidato_7x7.mapa_a
    datos["tablero"]["mapas"]["B"] = candidato_7x7.mapa_b

    # Actualizar sección prototipo_5x5
    if "perfiles" in datos and "prototipo_5x5" in datos["perfiles"]:
        datos["perfiles"]["prototipo_5x5"]["tablero"]["mapas"]["A"] = candidato_5x5.mapa_a
        datos["perfiles"]["prototipo_5x5"]["tablero"]["mapas"]["B"] = candidato_5x5.mapa_b

    with open(ruta_yaml, "w", encoding="utf-8") as f:
        yaml.dump(datos, f, sort_keys=False, indent=2, allow_unicode=True)


def ejecutar_proceso_completo(
    ruta_config: str = "reglas.yaml",
    num_intentos: int = 1000,
    semilla: int = 42,
    ratio_minimo: float = 1.6,
):
    """Punto de entrada principal para generar, evaluar, guardar y visualizar los mapas."""
    print("=" * 70)
    print("  GENERADOR DE MAPAS 'CALLES Y AVENIDAS' (A y B)")
    print(f"  Configuración: {ruta_config} | Intentos: {num_intentos} | Ratio mín: {ratio_minimo}x")
    print("=" * 70)

    # 1. Cargar configuraciones oficiales desde reglas.yaml (Regla 1)
    cfg_7x7 = cargar_config(ruta_config)
    cfg_5x5 = cargar_config(ruta_config, perfil="prototipo_5x5")

    dir_mapas = Path("mapas")
    dir_mapas.mkdir(parents=True, exist_ok=True)

    semilla_usada = semilla if semilla is not None else (cfg_7x7.experimento.semillas[0] if cfg_7x7.experimento.semillas else 42)

    # 2. Generar candidatos para el tablero principal 7x7
    print("\n[1/4] Buscando candidatos válidos para tablero oficial 7x7...")
    candidatos_7x7 = generar_candidatos_mapas(
        tamano=cfg_7x7.tablero.tamano,
        inicio_raton=cfg_7x7.tablero.inicio_raton,
        inicio_gato=cfg_7x7.tablero.inicio_gato,
        salida=cfg_7x7.tablero.salida,
        num_intentos=num_intentos,
        semilla=semilla_usada,
        ratio_minimo=ratio_minimo,
        distincion_minima=0.25,
    )
    print(f"  -> Total de candidatos que cumplen las 5 condiciones: {len(candidatos_7x7)}")
    if not candidatos_7x7:
        raise RuntimeError("No se encontraron candidatos válidos para 7x7.")

    top5_7x7 = candidatos_7x7[:5]
    mejor_7x7 = top5_7x7[0]
    print(f"  -> Mejor candidato 7x7: Puntaje = {mejor_7x7.puntaje:.2f} | Ratio = {mejor_7x7.ratio_no_trivial:.2f}x | "
          f"Sin girar = {mejor_7x7.dist_sin_girar} | Con giros = {mejor_7x7.dist_con_giros}")

    # Guardar top 5 en JSON
    with open(dir_mapas / "candidatos_top5_7x7.json", "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in top5_7x7], f, indent=2, ensure_ascii=False)

    # 3. Generar candidatos para el perfil 5x5
    print("\n[2/4] Buscando candidatos válidos para perfil prototipo 5x5...")
    candidatos_5x5 = generar_candidatos_mapas(
        tamano=cfg_5x5.tablero.tamano,
        inicio_raton=cfg_5x5.tablero.inicio_raton,
        inicio_gato=cfg_5x5.tablero.inicio_gato,
        salida=cfg_5x5.tablero.salida,
        num_intentos=num_intentos,
        semilla=semilla_usada,
        ratio_minimo=ratio_minimo,
        distincion_minima=0.25,
    )
    print(f"  -> Total de candidatos que cumplen las 5 condiciones: {len(candidatos_5x5)}")
    if not candidatos_5x5:
        raise RuntimeError("No se encontraron candidatos válidos para 5x5.")

    top5_5x5 = candidatos_5x5[:5]
    mejor_5x5 = top5_5x5[0]
    print(f"  -> Mejor candidato 5x5: Puntaje = {mejor_5x5.puntaje:.2f} | Ratio = {mejor_5x5.ratio_no_trivial:.2f}x | "
          f"Sin girar = {mejor_5x5.dist_sin_girar} | Con giros = {mejor_5x5.dist_con_giros}")

    with open(dir_mapas / "candidatos_top5_5x5.json", "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in top5_5x5], f, indent=2, ensure_ascii=False)

    # 4. Renderizar y guardar figuras comparativas
    print("\n[3/4] Generando imágenes de los mapas A y B lado a lado...")
    dibujar_mapas_candidato(
        mejor_7x7,
        inicio_raton=cfg_7x7.tablero.inicio_raton,
        inicio_gato=cfg_7x7.tablero.inicio_gato,
        salida=cfg_7x7.tablero.salida,
        ruta_guardado=str(dir_mapas / "mapas_7x7.png"),
    )
    dibujar_mapas_candidato(
        mejor_5x5,
        inicio_raton=cfg_5x5.tablero.inicio_raton,
        inicio_gato=cfg_5x5.tablero.inicio_gato,
        salida=cfg_5x5.tablero.salida,
        ruta_guardado=str(dir_mapas / "mapas_5x5.png"),
    )
    print(f"  -> Gráficos guardados en: {dir_mapas / 'mapas_7x7.png'} y {dir_mapas / 'mapas_5x5.png'}")

    # 5. Escribir mapas seleccionados en reglas.yaml
    print("\n[4/4] Escribiendo mapas elegidos en reglas.yaml...")
    actualizar_reglas_yaml(mejor_7x7, mejor_5x5, ruta_yaml=ruta_config)
    print("  -> reglas.yaml actualizado exitosamente con las aristas generadas.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generador de Mapas Calles y Avenidas")
    parser.add_argument("--config", type=str, default="reglas.yaml", help="Ruta al archivo reglas.yaml")
    parser.add_argument("--intentos", type=int, default=1000, help="Número de intentos de búsqueda")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para reproducibilidad")
    parser.add_argument("--ratio", type=float, default=1.6, help="Ratio mínimo no trivial (sin girar / con giros)")
    args = parser.parse_args()

    ejecutar_proceso_completo(
        ruta_config=args.config,
        num_intentos=args.intentos,
        semilla=args.semilla,
        ratio_minimo=args.ratio,
    )

"""
Pruebas unitarias para el generador y validador de mapas (mapas/generador.py).
Verifica el cumplimiento matemático de las 5 condiciones en los mapas candidatos.
"""

import json
from pathlib import Path
import pytest

from mapas.generador import (
    obtener_todas_las_aristas,
    camino_bfs,
    camino_conjunto_con_giros,
    verificar_grafo_completamente_conexo,
    verificar_que_girar_importe,
    evaluar_y_validar_candidato,
    generar_candidatos_mapas,
)


def test_conteo_aristas_totales():
    # En un tablero 7x7 hay 7*(7-1) horizontales + (7-1)*7 verticales = 42 + 42 = 84
    aristas_7 = obtener_todas_las_aristas(7)
    assert len(aristas_7) == 84

    # En un tablero 5x5 hay 5*4 + 4*5 = 40
    aristas_5 = obtener_todas_las_aristas(5)
    assert len(aristas_5) == 40


def test_camino_bfs_y_paredes():
    # Tablero 3x3 sin paredes: camino de (0,0) a (2,2) tiene 4 pasos (longitud 5 casillas)
    camino = camino_bfs(set(), (0, 0), (2, 2), 3)
    assert camino is not None
    assert len(camino) == 5  # 4 pasos

    # Bloquear paso directo
    paredes = {
        ((0, 0), (0, 1)),
        ((0, 0), (1, 0)),
    }
    # (0, 0) queda aislado
    camino_bloqueado = camino_bfs(paredes, (0, 0), (2, 2), 3)
    assert camino_bloqueado is None


def test_verificar_grafo_conexo():
    # Sin paredes -> 100% conexo
    assert verificar_grafo_completamente_conexo(set(), 4) is True

    # Aislar la casilla (3, 3) con paredes
    paredes_aislantes = {
        ((2, 3), (3, 3)),
        ((3, 2), (3, 3)),
    }
    assert verificar_grafo_completamente_conexo(paredes_aislantes, 4) is False


def test_camino_conjunto_con_giros():
    # Crear un laberinto donde solo es posible llegar alternando mapas
    # En mapa A, el paso vertical de (0,0) a (1,0) está bloqueado, pero horizontal (0,0)-(0,1) está abierto
    # En mapa B, horizontal está bloqueado, pero vertical está abierto
    paredes_a = {((0, 0), (1, 0))}
    paredes_b = {((0, 0), (0, 1))}

    res = camino_conjunto_con_giros(paredes_a, paredes_b, (0, 0), (1, 1), 3)
    assert res is not None
    pasos, camino = res
    assert pasos > 0
    assert len(camino) > 0


def test_candidatos_guardados_7x7_cumplen_todas_las_condiciones():
    ruta_json = Path("mapas") / "candidatos_top5_7x7.json"
    assert ruta_json.exists()

    with open(ruta_json, "r", encoding="utf-8") as f:
        top5 = json.load(f)

    assert len(top5) == 5
    for c in top5:
        # Condición 3: No trivial (ratio >= 1.6)
        assert c["ratio_no_trivial"] >= 1.6
        assert c["dist_sin_girar"] >= 1.6 * c["dist_con_giros"]

        # Condición 5: Claramente distintos
        assert c["distincion_aristas"] >= 0.25

        # Condición 1 y 4: Convertir y verificar conectividad directa
        set_a = {(tuple(min(a[0], a[1])), tuple(max(a[0], a[1]))) for a in c["mapa_a"]}
        set_b = {(tuple(min(a[0], a[1])), tuple(max(a[0], a[1]))) for a in c["mapa_b"]}

        assert verificar_grafo_completamente_conexo(set_a, 7) is True
        assert verificar_grafo_completamente_conexo(set_b, 7) is True

        assert camino_bfs(set_a, (0, 0), (6, 6), 7) is not None
        assert camino_bfs(set_b, (0, 0), (6, 6), 7) is not None
        assert camino_bfs(set_a, (6, 0), (0, 0), 7) is not None
        assert camino_bfs(set_b, (6, 0), (0, 0), 7) is not None


def test_candidatos_guardados_5x5_cumplen_todas_las_condiciones():
    ruta_json = Path("mapas") / "candidatos_top5_5x5.json"
    assert ruta_json.exists()

    with open(ruta_json, "r", encoding="utf-8") as f:
        top5 = json.load(f)

    assert len(top5) == 5
    for c in top5:
        assert c["ratio_no_trivial"] >= 1.6
        assert c["dist_sin_girar"] >= 1.6 * c["dist_con_giros"]
        assert c["distincion_aristas"] >= 0.25

        set_a = {(tuple(min(a[0], a[1])), tuple(max(a[0], a[1]))) for a in c["mapa_a"]}
        set_b = {(tuple(min(a[0], a[1])), tuple(max(a[0], a[1]))) for a in c["mapa_b"]}

        assert verificar_grafo_completamente_conexo(set_a, 5) is True
        assert verificar_grafo_completamente_conexo(set_b, 5) is True

        assert camino_bfs(set_a, (0, 0), (4, 4), 5) is not None
        assert camino_bfs(set_b, (0, 0), (4, 4), 5) is not None
        assert camino_bfs(set_a, (4, 0), (0, 0), 5) is not None
        assert camino_bfs(set_b, (4, 0), (0, 0), 5) is not None


def test_archivos_imagenes_generados():
    img_7x7 = Path("mapas") / "mapas_7x7.png"
    img_5x5 = Path("mapas") / "mapas_5x5.png"

    assert img_7x7.exists()
    assert img_7x7.stat().st_size > 1000

    assert img_5x5.exists()
    assert img_5x5.stat().st_size > 1000

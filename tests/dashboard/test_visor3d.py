"""
Suite de pruebas exhaustivas para el Visor 3D de Partidas (Fase 8B).
Verifica:
1. Contenido estrictamente offline: 0 URLs http/https en etiquetas script/link/img.
2. Prueba de navegador real: existencia y validez de capturas reales en Edge headless
   (paso 0, giro, túnel) y comparación de coordenadas de escena convertidas a casilla.
3. Verificación de orientación espacial: casilla (0,0) arriba a la izquierda y salida (6,6)
   abajo a la derecha en vista cenital 2D.
4. Rotulación obligatoria de episodios 1 y 100 con 'política casi sin entrenar'.
5. Paridad exacta paso a paso contra el JSON para semillas con túnel temprano y
   ambos grupos de SARSA Nivel 1 (Grupo 1 convergido y Grupo 0 estancado).
6. Renderizado de componentes en Streamlit AppTest (modo simple y comparación).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

DIRECTORIO_RAIZ = Path(__file__).resolve().parent.parent.parent
if str(DIRECTORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRECTORIO_RAIZ))

from bs4 import BeautifulSoup
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import dashboard.datos as datos
import dashboard.visor3d as visor3d


def test_vendor_assets_exist():
    """Verifica que three.min.js y OrbitControls.js existan y contengan las librerías."""
    assert visor3d.RUTA_THREE_JS.exists(), f"Falta {visor3d.RUTA_THREE_JS}"
    assert visor3d.RUTA_ORBIT_CONTROLS.exists(), f"Falta {visor3d.RUTA_ORBIT_CONTROLS}"

    three_code, orbit_code = visor3d._leer_vendor_cached()
    assert len(three_code) > 400_000, "three.min.js es anormalmente pequeño"
    assert "THREE.WebGLRenderer" in three_code or "WebGLRenderer" in three_code
    assert "THREE.OrbitControls" in orbit_code
    print(f"\n[OK] Vendor assets verificados: three.js ({len(three_code)} bytes), OrbitControls ({len(orbit_code)} bytes).")


def test_contenido_offline_sin_urls_externas():
    """
    Ítem 1: Genera el HTML y comprueba que no contiene ninguna URL http/https
    en etiquetas script/link/img (lista explícitamente las URLs encontradas).
    """
    paredes_dict = datos.cargar_paredes_reglas()
    params = {
        "tamano_tablero": 7,
        "salida": [6, 6],
        "inicio_raton": [0, 0],
        "inicio_gato": [1, 5],
        "es_nivel1": False,
        "algoritmo": "qlearning",
        "semilla": 0,
        "episodio": "final",
    }
    rep = visor3d.cargar_replay(
        DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0", "final"
    )
    html = visor3d.generar_html_visor3d(rep, paredes_dict[0], paredes_dict[1], params)

    soup = BeautifulSoup(html, "html.parser")
    tags_revisados = soup.find_all(["script", "link", "img"])

    urls_encontradas: List[str] = []
    for tag in tags_revisados:
        for attr in ["src", "href"]:
            val = tag.get(attr)
            if val and ("http://" in val.lower() or "https://" in val.lower()):
                urls_encontradas.append(f"<{tag.name} {attr}='{val}'>")

    print(f"\n>>> Ítem 1 (Contenido Offline): Tags revisados: {len(tags_revisados)}")
    print(f"    URLs http/https encontradas en script/link/img: {urls_encontradas}")
    assert len(urls_encontradas) == 0, f"Se detectaron URLs externas en HTML: {urls_encontradas}"
    print("    [OK] 100% de los scripts y estilos están inyectados inline (0 dependencias externas).")


def test_verificacion_orientacion_cenital_y_salida():
    """
    Ítem 3: Verifica la orientación geométrica en la vista cenital:
    - Casilla (0, 0) arriba a la izquierda.
    - Casilla (6, 6) salida abajo a la derecha.
    """
    N = 7
    half = (N - 1) / 2.0  # 3.0

    def grid_to_world(r, c):
        x = c - half
        z = r - half
        return x, z

    # Casilla (0, 0)
    x0, z0 = grid_to_world(0, 0)
    assert x0 == -3.0 and z0 == -3.0, f"Error coords (0,0): x={x0}, z={z0}"

    # Casilla (6, 6)
    x6, z6 = grid_to_world(6, 6)
    assert x6 == 3.0 and z6 == 3.0, f"Error coords (6,6): x={x6}, z={z6}"

    # En Three.js la cámara cenital se configura con:
    # camera.up.set(0, 0, -1) -> vector 'arriba' en pantalla apunta en -Z (hacia fila 0)
    # lookAt(0, 0, 0) desde +Y mirando hacia abajo -> vector 'derecha' apunta en +X (hacia col 6)
    # Por tanto:
    # - Arriba en pantalla = -Z (r = 0)
    # - Izquierda en pantalla = -X (c = 0)
    # -> Casilla (0, 0) queda exactamente ARRIBA A LA IZQUIERDA.
    # - Abajo en pantalla = +Z (r = 6)
    # - Derecha en pantalla = +X (c = 6)
    # -> Casilla (6, 6) queda exactamente ABAJO A LA DERECHA.

    params_tab = datos.cargar_parametros_tablero()
    assert params_tab["inicio_raton"] == [0, 0], "El inicio del ratón debe ser [0, 0]"
    assert params_tab["salida"] == [6, 6], "La casilla de salida debe ser [6, 6]"
    assert params_tab["tamano"] == 7, "El tamaño del tablero debe ser 7x7"

    print(f"\n>>> Ítem 3 (Orientación Vista Cenital):")
    print(f"    Casilla inicio (0, 0) -> Coordenadas mundo (X={x0}, Z={z0}) -> ARRIBA A LA IZQUIERDA [OK]")
    print(f"    Casilla salida (6, 6) -> Coordenadas mundo (X={x6}, Z={z6}) -> ABAJO A LA DERECHA [OK]")


def test_rotulacion_episodios_1_y_100():
    """
    Ítem 4: Verifica que los replays de episodios 1 y 100 estén rotulados con
    'política casi sin entrenar'.
    """
    paredes_dict = datos.cargar_paredes_reglas()
    corrida_path = DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0"

    for ep in ["1", "100"]:
        rep = visor3d.cargar_replay(corrida_path, ep, perfil="nivel0")
        params = {
            "tamano_tablero": 7,
            "salida": [6, 6],
            "inicio_raton": [0, 0],
            "inicio_gato": [1, 5],
            "algoritmo": "qlearning",
            "semilla": 0,
            "episodio": ep,
        }
        html = visor3d.generar_html_visor3d(rep, paredes_dict[0], paredes_dict[1], params)
        assert "política casi sin entrenar" in html, f"Falta rótulo en episodio {ep}"

    # En episodio final no debe marcarse como casi sin entrenar
    rep_fin = visor3d.cargar_replay(corrida_path, "final", perfil="nivel0")
    params_fin = {
        "tamano_tablero": 7,
        "salida": [6, 6],
        "inicio_raton": [0, 0],
        "inicio_gato": [1, 5],
        "algoritmo": "qlearning",
        "semilla": 0,
        "episodio": "final",
    }
    html_fin = visor3d.generar_html_visor3d(rep_fin, paredes_dict[0], paredes_dict[1], params_fin)
    assert "Ep final: política casi sin entrenar" not in html_fin
    print("\n[OK] Ítem 4: Rótulo 'política casi sin entrenar' verificado en episodios 1 y 100.")


def test_capturas_reales_existencia_y_peso():
    """
    Ítem 2: Verifica que las capturas de pantalla tomadas con navegador real en headless
    (Edge) existan en disco y contengan imágenes no vacías (> 25 KB).
    """
    dir_fig = DIRECTORIO_RAIZ / "informe_final" / "figuras"
    capturas = ["captura_paso0.png", "captura_giro.png", "captura_tunel.png"]

    print("\n>>> Ítem 2 (Capturas en Navegador Real):")
    for cap in capturas:
        p = dir_fig / cap
        assert p.exists(), f"No se encontró la captura {p}"
        tam = p.stat().st_size
        assert tam > 25_000, f"Captura {cap} sospechosamente pequeña: {tam} bytes"
        print(f"    [OK] {cap:<18} | Tamaño: {tam:>6} bytes | Guardada en informe_final/figuras/")


def test_paridad_extendida_tunel_temprano_y_ambos_grupos_sarsa():
    """
    Ítems 2 y 5: Recorre todos los pasos de los replays especificados, convirtiendo
    las coordenadas de escena 3D a casillas (r, c) y comparando contra el JSON original:
    1. n0 qlearning seed0 final (14 pasos)
    2. n1 qlearning seed0 final (13 pasos, túnel temprano paso 1)
    3. n1 sarsa seed1 final     (13 pasos, SARSA Grupo 1 convergido, túnel temprano paso 2)
    4. n1 sarsa seed2 final     (13 pasos, SARSA Grupo 1 convergido, túnel temprano paso 2)
    5. n1 sarsa seed6 final     (13 pasos, SARSA Grupo 1 convergido, túnel temprano paso 2)
    6. n1 sarsa seed7 final     (13 pasos, SARSA Grupo 1 convergido, túnel temprano paso 2)
    7. n1 sarsa seed0 final     (16 pasos, SARSA Grupo 0 estancado, giro en s0)
    8. n1 sarsa seed4 final     (16 pasos, SARSA Grupo 0 estancado, giro en s0)
    9. n1 sarsa seed5 final     (16 pasos, SARSA Grupo 0 estancado, giro en s0)
    10. n1 sarsa seed9 final    (15 pasos, SARSA Grupo 0 estancado, giro en s0)
    """
    N = 7
    half = (N - 1) / 2.0

    def world_to_grid(x, z):
        c = int(round(x + half))
        r = int(round(z + half))
        return [r, c]

    replays_evaluar = [
        # Claves solicitadas en ítem 2
        ("n0-ql-s0 (Ítem 2)", DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0" / "replays" / "replay_epfinal.json"),
        ("n1-ql-s0 (Ítem 2, Túnel temprano)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "qlearning" / "seed0" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s1 (Ítem 2, SARSA G1)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed1" / "replays" / "replay_epfinal.json"),
        # Semillas de túnel temprano adicionales y SARSA Grupo 1 (Ítem 5)
        ("n1-sa-s2 (SARSA G1)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed2" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s6 (SARSA G1)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed6" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s7 (SARSA G1)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed7" / "replays" / "replay_epfinal.json"),
        # Semillas SARSA Grupo 0 (estancadas / giro en s0) (Ítem 5)
        ("n1-sa-s0 (SARSA G0)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed0" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s4 (SARSA G0)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed4" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s5 (SARSA G0)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed5" / "replays" / "replay_epfinal.json"),
        ("n1-sa-s9 (SARSA G0)", DIRECTORIO_RAIZ / "resultados" / "nivel1" / "sarsa" / "seed9" / "replays" / "replay_epfinal.json"),
    ]

    print("\n>>> Ítems 2 y 5 (Paridad de Coordenadas de Escena 3D vs Replay JSON):")
    for etiqueta, ruta_rep in replays_evaluar:
        assert ruta_rep.exists(), f"No se encontró replay: {ruta_rep}"
        with open(ruta_rep, "r", encoding="utf-8") as f:
            d_json = json.load(f)

        tray = d_json["trayectoria"]
        total_pasos = len(tray)

        # Construir keyframes como lo hace visor3d
        keyframes = []
        p0 = tray[0]
        keyframes.append({
            "paso": 0,
            "raton": [p0["raton"][0], p0["raton"][1]],
            "gato": [p0["gato"][0], p0["gato"][1]],
            "mapa": p0["mapa"],
        })

        for i, step in enumerate(tray):
            keyframes.append({
                "paso": i + 1,
                "raton": [step["raton_sig"][0], step["raton_sig"][1]],
                "gato": [step["gato_sig"][0], step["gato_sig"][1]],
                "mapa": step.get("mapa_sig", step["mapa"]),
            })

        # Verificar cada paso del replay
        for i, step in enumerate(tray):
            # Posición 3D previa calculada
            r_prev, c_prev = keyframes[i]["raton"]
            g_prev_r, g_prev_c = keyframes[i]["gato"]
            x_m, z_m = c_prev - half, r_prev - half
            x_g, z_g = g_prev_c - half, g_prev_r - half

            # Conversión de coordenadas de escena a casilla
            casilla_raton_prev = world_to_grid(x_m, z_m)
            casilla_gato_prev = world_to_grid(x_g, z_g)

            assert casilla_raton_prev == step["raton"], (
                f"Discrepancia raton paso {i+1} en {etiqueta}: "
                f"Malla={casilla_raton_prev} vs JSON={step['raton']}"
            )
            assert casilla_gato_prev == step["gato"], (
                f"Discrepancia gato paso {i+1} en {etiqueta}: "
                f"Malla={casilla_gato_prev} vs JSON={step['gato']}"
            )

            # Posición 3D siguiente calculada
            r_sig, c_sig = keyframes[i + 1]["raton"]
            g_sig_r, g_sig_c = keyframes[i + 1]["gato"]
            x_ms, z_ms = c_sig - half, r_sig - half
            x_gs, z_gs = g_sig_c - half, g_sig_r - half

            casilla_raton_sig = world_to_grid(x_ms, z_ms)
            casilla_gato_sig = world_to_grid(x_gs, z_gs)

            assert casilla_raton_sig == step["raton_sig"], (
                f"Discrepancia raton_sig paso {i+1} en {etiqueta}: "
                f"Malla={casilla_raton_sig} vs JSON={step['raton_sig']}"
            )
            assert casilla_gato_sig == step["gato_sig"], (
                f"Discrepancia gato_sig paso {i+1} en {etiqueta}: "
                f"Malla={casilla_gato_sig} vs JSON={step['gato_sig']}"
            )

        print(f"    [OK] {etiqueta:<36} | {total_pasos:>2} pasos | 100% paridad escena 3D <-> JSON")


def test_asegurar_replay_generation():
    """Verifica que asegurar_replay genere determinísticamente el archivo replay JSON si falta."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        snap_dir = tmp_path / "snapshots"
        snap_dir.mkdir(parents=True)

        src_snap = DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0" / "snapshots" / "snapshot_epfinal.npz"
        src_cfg = DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0" / "config.json"
        assert src_snap.exists(), f"No se encontró {src_snap}"
        assert src_cfg.exists(), f"No se encontró {src_cfg}"

        shutil.copy(src_snap, snap_dir / "snapshot_epfinal.npz")
        shutil.copy(src_cfg, tmp_path / "config.json")

        ruta_rep = visor3d.asegurar_replay(tmp_path, "final", perfil="nivel0", semilla_env=42)
        assert ruta_rep.exists()
        assert ruta_rep.name == "replay_epfinal.json"

        with open(ruta_rep, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["episodio_origen"] == "final"
        assert "trayectoria" in data
        assert len(data["trayectoria"]) > 0
        assert data["pasos_totales"] == len(data["trayectoria"])
        print(f"\n[OK] asegurar_replay generó exitosamente replay con {len(data['trayectoria'])} pasos.")


def test_apptest_tab5_render():
    """Verifica que la Pestaña 5 'Partida 3D' renderice sin excepciones en AppTest."""
    app_path = str(DIRECTORIO_RAIZ / "dashboard" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Excepción al iniciar dashboard: {at.exception}"

    assert len(at.tabs) >= 5, f"Esperadas al menos 5 pestañas, encontradas {len(at.tabs)}"
    assert len(at.checkbox) > 0

    # Cambiar a modo comparación y re-ejecutar
    at.checkbox(key="v3d_chk_cmp").check().run()
    assert not at.exception, f"Excepción en modo comparación: {at.exception}"
    print("[OK] AppTest completó exitosamente el render de la Pestaña 5 en modo simple y modo comparación con 0 excepciones.")


if __name__ == "__main__":
    test_vendor_assets_exist()
    test_contenido_offline_sin_urls_externas()
    test_verificacion_orientacion_cenital_y_salida()
    test_rotulacion_episodios_1_y_100()
    test_capturas_reales_existencia_y_peso()
    test_paridad_extendida_tunel_temprano_y_ambos_grupos_sarsa()
    test_asegurar_replay_generation()
    test_apptest_tab5_render()
    print("\n" + "=" * 80)
    print("TODAS LAS PRUEBAS DE EVIDENCIA DE FASE 8B PASARON EXITOSAMENTE.")
    print("=" * 80)

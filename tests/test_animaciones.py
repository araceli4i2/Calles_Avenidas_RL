"""
Pruebas unitarias para el módulo metricas/animaciones.py (Fase 9).
"""

from pathlib import Path
import pytest
from PIL import Image

from metricas.animaciones import (
    encontrar_semillas_representativas,
    asegurar_replay,
    generar_gif_partida,
    generar_gif_evolucion_lado_a_lado,
    generar_gif_comparativo,
)


def test_encontrar_semillas_representativas():
    base_dir = Path("resultados/nivel0")
    if not base_dir.exists():
        pytest.skip("No se encuentra resultados/nivel0")

    semillas = encontrar_semillas_representativas(base_dir=base_dir, metrica="subopt_v_s0")
    assert "qlearning" in semillas
    assert "sarsa" in semillas
    assert "montecarlo" in semillas
    assert semillas["qlearning"] == 3
    assert semillas["sarsa"] == 0
    assert semillas["montecarlo"] == 2


def test_asegurar_replay_existente():
    base_dir = Path("resultados/nivel0")
    carpeta_corrida = base_dir / "qlearning" / "seed3"
    if not carpeta_corrida.exists():
        pytest.skip("No existe corrida qlearning/seed3")

    p = asegurar_replay(carpeta_corrida, episodio="final")
    assert p.exists()
    assert p.name == "replay_epfinal.json"


def test_generar_gif_partida_individual(tmp_path):
    base_dir = Path("resultados/nivel0")
    p_rep = base_dir / "qlearning" / "seed3" / "replays" / "replay_epfinal.json"
    if not p_rep.exists():
        pytest.skip("No existe replay_epfinal.json")

    ruta_gif = tmp_path / "test_ql_final.gif"
    p_res = generar_gif_partida(
        ruta_replay=p_rep,
        ruta_gif=ruta_gif,
        fps=5.0,
        titulo="Test Q-Learning Final",
    )

    assert p_res.exists()
    tam_mb = p_res.stat().st_size / (1024 * 1024)
    assert 0.0 < tam_mb < 10.0

    # Validar con PIL
    with Image.open(p_res) as img:
        assert img.format == "GIF"
        assert getattr(img, "is_animated", False)
        # La trayectoria tiene 14 pasos + estado inicial = 15 frames
        assert img.n_frames == 15


def test_generar_gif_comparativo_ql_vs_sarsa(tmp_path):
    base_dir = Path("resultados/nivel0")
    p_ql = base_dir / "qlearning" / "seed3" / "replays" / "replay_epfinal.json"
    p_sa = base_dir / "sarsa" / "seed0" / "replays" / "replay_epfinal.json"
    if not (p_ql.exists() and p_sa.exists()):
        pytest.skip("Faltan replays de QL o SARSA")

    ruta_gif = tmp_path / "test_comparativo.gif"
    p_res = generar_gif_comparativo(
        ruta_replay_ql=p_ql,
        ruta_replay_sarsa=p_sa,
        ruta_gif=ruta_gif,
        fps=5.0,
        titulo_general="Test Comparativo QL vs SARSA",
    )

    assert p_res.exists()
    tam_mb = p_res.stat().st_size / (1024 * 1024)
    assert 0.0 < tam_mb < 10.0

    with Image.open(p_res) as img:
        assert img.format == "GIF"
        assert getattr(img, "is_animated", False)
        # Sarsa tiene 16 pasos, QL 14 pasos -> max 16 + inicial = 17 frames
        assert img.n_frames == 17

"""
Pruebas unitarias para el sistema de métricas y evaluación.
"""

import json
import pytest
import numpy as np

from metricas.seguimiento import SeguimientoMetricas
from metricas.evaluador import EvaluadorPolitica


def test_seguimiento_metricas_basico():
    seg = SeguimientoMetricas(nombre_agente="TestAgent", ventana_media_movil=5)
    for i in range(10):
        res = "queso" if i % 2 == 0 else "gato"
        seg.registrar_episodio(
            episodio=i + 1,
            recompensa_total=10.0 * i,
            pasos=5 + i,
            resultado=res,
            epsilon=1.0 - (i * 0.1),
            error_td_promedio=0.5,
        )

    assert len(seg.historial) == 10
    assert len(seg.obtener_recompensas()) == 10
    assert len(seg.obtener_pasos()) == 10
    assert len(seg.obtener_tasa_victorias()) == 10
    assert len(seg.obtener_recompensas_suavizadas()) == 10

    resumen = seg.resumen()
    assert resumen["nombre"] == "TestAgent"
    assert resumen["episodios_totales"] == 10
    assert 0.0 <= resumen["tasa_victoria_final"] <= 1.0


def test_exportar_json_metricas(tmp_path):
    seg = SeguimientoMetricas(nombre_agente="AgenteJSON", ventana_media_movil=2)
    seg.registrar_episodio(1, 100.0, 10, "queso", 0.9, 0.1)

    ruta = str(tmp_path / "metricas_test.json")
    seg.exportar_json(ruta)

    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    assert datos["agente"] == "AgenteJSON"
    assert len(datos["episodios"]) == 1
    assert datos["episodios"][0]["recompensa_total"] == 100.0


def test_evaluador_comparar_con_dp():
    v_agente = np.array([10.0, 20.0, 30.0])
    v_dp = np.array([10.0, 20.0, 30.0])
    pol_agente = np.array([0, 1, 2])
    pol_dp = np.array([0, 1, 2])

    comp = EvaluadorPolitica.comparar_con_dp(v_agente, pol_agente, v_dp, pol_dp)
    assert comp["rmse_vs_dp"] == 0.0
    assert comp["mae_vs_dp"] == 0.0
    assert comp["concordancia_politica_pct"] == 100.0

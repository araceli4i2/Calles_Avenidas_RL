"""
Script principal de ejecución y orquestación de experimentos
para el juego Calles y Avenidas.
Entrena y compara: DP, Monte Carlo, TD(0), Q-Learning y SARSA.
Guarda métricas reproducibles, configuraciones y figuras gráficas.
"""

import argparse
import datetime
import json
import shutil
from pathlib import Path
from typing import Dict

from entornos.config_loader import cargar_configuracion
from entornos.calles_avenidas import CallesAvenidasEnv as EntornoCallesYAvenidas
from agentes.dp import AgenteIteracionValor
from agentes.montecarlo import AgenteMonteCarlo
from agentes.td0 import AgenteTD0
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from metricas.evaluador import EvaluadorPolitica
from metricas.seguimiento import SeguimientoMetricas
from resultados.visualizador import (
    graficar_evolucion_recompensas,
    graficar_tasa_victorias,
    graficar_convergencia_vs_dp,
    graficar_mapa_calor_politica,
    graficar_resumen_comparativo,
)


def ejecutar_experimento_completo(ruta_config: str = "reglas.yaml", episodios_override: int = None):
    # 1. Cargar configuración estricta
    print("=" * 70)
    print("  PROYECTO: CALLES Y AVENIDAS - APRENDIZAJE POR REFUERZO")
    print(f"  Cargando configuración desde: {ruta_config}")
    print("=" * 70)

    config = cargar_configuracion(ruta_config)
    entorno = EntornoCallesYAvenidas(config)
    evaluador = EvaluadorPolitica(entorno)

    # 2. Crear directorio reproducible para la corrida
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_corrida = Path("resultados") / "experimentos" / f"corrida_{timestamp}"
    dir_corrida.mkdir(parents=True, exist_ok=True)
    dir_graficos = dir_corrida / "graficos"
    dir_graficos.mkdir(parents=True, exist_ok=True)

    # Guardar copia exacta de la configuración (Regla 3)
    shutil.copy(ruta_config, dir_corrida / "reglas_usadas.yaml")

    print(f"\n[1/6] Entrenando Programación Dinámica (Iteración de Valor - Ground Truth)...")
    agente_dp = AgenteIteracionValor(entorno)
    res_dp = agente_dp.entrenar()
    agente_dp.guardar(str(dir_corrida / "modelo_dp.npz"))
    print(f"  -> Convergencia alcanzada en {res_dp['iteraciones_totales']} iteraciones (Delta: {res_dp['delta_final']:.6f})")

    # Guardar mapa de calor de DP
    graficar_mapa_calor_politica(
        agente_dp.V,
        agente_dp.politica,
        entorno,
        pos_gato=config.tablero.inicio_gato,
        config_paredes=0,
        titulo="DP: Función de Valor V*(s) y Política Óptima",
        ruta_guardado=str(dir_graficos / "dp_valor_politica_config_A.png"),
    )

    # 3. Entrenar agentes libres de modelo
    agentes_model_free = {
        "Monte_Carlo": AgenteMonteCarlo(entorno),
        "TD_0": AgenteTD0(entorno),
        "Q_Learning": AgenteQLearning(entorno),
        "SARSA": AgenteSARSA(entorno),
    }

    dict_metricas: Dict[str, SeguimientoMetricas] = {}
    resumen_evaluaciones = {}

    paso_agente = 2
    for nombre, agente in agentes_model_free.items():
        paso_agente += 1
        num_eps = episodios_override or int(config.experimento.episodios.get("nivel0", 500))
        print(f"\n[{paso_agente}/6] Entrenando agente {nombre} ({num_eps} episodios)...")

        # Fijar semilla determinista
        semilla_base = config.experimento.semillas[0] if config.experimento.semillas else 42
        agente.fijar_semilla(semilla_base)
        entorno.fijar_semilla(semilla_base)

        metricas = agente.entrenar(num_episodios=num_eps, agente_dp_referencia=agente_dp)
        dict_metricas[nombre] = metricas

        # Guardar modelo entrenado
        agente.guardar(str(dir_corrida / f"modelo_{nombre.lower()}.npz"))
        metricas.exportar_json(str(dir_corrida / f"metricas_{nombre.lower()}.json"))

        # Evaluación empírica greedy
        num_partidas = getattr(config.experimento, "partidas_evaluacion", 50)
        eval_res = evaluador.evaluar_episodios(
            agente,
            num_episodios=num_partidas,
            semilla_base=semilla_base,
        )
        resumen_evaluaciones[nombre] = eval_res
        print(f"  -> Recompensa media en evaluación greedy: {eval_res['recompensa_media']:.2f}")
        print(f"  -> Tasa de victoria en evaluación: {eval_res['tasa_victoria'] * 100:.1f}%")

    # Evaluación de DP para comparación
    num_partidas = getattr(config.experimento, "partidas_evaluacion", 50)
    semilla_base = config.experimento.semillas[0] if config.experimento.semillas else 42
    eval_dp = evaluador.evaluar_episodios(
        agente_dp,
        num_episodios=num_partidas,
        semilla_base=semilla_base,
    )
    resumen_evaluaciones["Iteracion_de_Valor"] = eval_dp

    # 4. Generar y exportar gráficos comparativos
    print("\n[6/6] Generando figuras comparativas y curvas de evolución...")
    graficar_evolucion_recompensas(
        dict_metricas, ruta_guardado=str(dir_graficos / "comparacion_retornos.png")
    )
    graficar_tasa_victorias(
        dict_metricas, ruta_guardado=str(dir_graficos / "comparacion_tasas_victoria.png")
    )
    graficar_convergencia_vs_dp(
        dict_metricas, ruta_guardado=str(dir_graficos / "convergencia_vs_dp.png")
    )
    graficar_resumen_comparativo(
        resumen_evaluaciones, ruta_guardado=str(dir_graficos / "resumen_comparativo_barras.png")
    )

    # Copiar también los gráficos al directorio general resultados/graficos/
    dir_graficos_gen = Path("resultados") / "graficos"
    dir_graficos_gen.mkdir(parents=True, exist_ok=True)
    for g_file in dir_graficos.glob("*.png"):
        shutil.copy(g_file, dir_graficos_gen / g_file.name)

    # Guardar resumen consolidado
    with open(dir_corrida / "resumen_evaluaciones.json", "w", encoding="utf-8") as f:
        json.dump(resumen_evaluaciones, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("  RESUMEN FINAL DE COMPARACIÓN (EVALUACIÓN GREEDY)")
    print("=" * 70)
    print(f"{'Algoritmo':<22} | {'Recompensa Media':<18} | {'Tasa Victoria':<14} | {'Pasos Medios':<12}")
    print("-" * 70)
    for alg, m in resumen_evaluaciones.items():
        print(f"{alg:<22} | {m['recompensa_media']:<18.2f} | {m['tasa_victoria']*100:<13.1f}% | {m['pasos_medio']:<12.1f}")
    print("=" * 70)
    print(f"Experimento completado y guardado en: {dir_corrida}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orquestador de RL: Calles y Avenidas")
    parser.add_argument("--config", type=str, default="reglas.yaml", help="Ruta al archivo de reglas YAML")
    parser.add_argument("--episodios", type=int, default=None, help="Sobrescribir número de episodios")
    args = parser.parse_args()

    ejecutar_experimento_completo(ruta_config=args.config, episodios_override=args.episodios)

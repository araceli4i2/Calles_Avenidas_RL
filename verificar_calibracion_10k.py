"""
Script de verificación rigurosa de calibración a gran escala:
- Evalúa las 3 políticas (Aleatoria, BFS Sin Giro, BFS Con Giro)
- 10.000 partidas por semilla para 3 semillas fijas: 42, 43, 44 (total 30.000 partidas por política)
- Calcula media, desviación estándar e intervalo de confianza del 95% de la tasa de salida.
- Verifica que el IC del 95% completo para la política aleatoria sea >= 0.5%.
"""

from collections import deque
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np

directorio_raiz = Path(__file__).resolve().parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
from agentes.politicas_referencia import PoliticaBFSConGiro, PoliticaBFSSinGiro


def simular_bloque_10k(env: CallesAvenidasEnv, politica_nombre: str, pol_obj, num_partidas: int, semilla: int) -> Dict[str, Any]:
    rng = np.random.default_rng(semilla)
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_totales = 0
    recompensa_total = 0.0

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 10_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        r_ep = 0.0

        while not (terminado or truncado):
            if pol_obj is None:
                accion = int(rng.integers(0, env.num_acciones))
            else:
                accion = pol_obj.seleccionar_accion(estado)

            estado, r, terminado, truncado, info = env.step(accion)
            r_ep += r

        conteo[info["tipo_de_fin"]] += 1
        pasos_totales += info["pasos"]
        recompensa_total += r_ep

    pct_salida = (conteo["salida"] / num_partidas) * 100.0
    pct_captura = (conteo["captura"] / num_partidas) * 100.0
    pct_tiempo = (conteo["tiempo_agotado"] / num_partidas) * 100.0

    return {
        "salida_conteo": conteo["salida"],
        "captura_conteo": conteo["captura"],
        "tiempo_conteo": conteo["tiempo_agotado"],
        "salida_pct": pct_salida,
        "captura_pct": pct_captura,
        "tiempo_agotado_pct": pct_tiempo,
        "pasos_medios": pasos_totales / num_partidas,
        "recompensa_media": recompensa_total / num_partidas,
    }


def ejecutar_verificacion():
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)

    pol_sin = PoliticaBFSSinGiro(env)
    pol_con = PoliticaBFSConGiro(env)

    semillas = [42, 43, 44]
    n_partidas_por_semilla = 10000

    politicas = [
        ("Aleatoria", None),
        ("BFS Sin Giro", pol_sin),
        ("BFS Con Giro", pol_con),
    ]

    reporte_completo = {
        "hash_config": config.hash_sha256,
        "semillas": semillas,
        "partidas_por_semilla": n_partidas_por_semilla,
        "total_partidas_por_politica": n_partidas_por_semilla * len(semillas),
        "politicas": {},
    }

    print("=" * 80)
    print("VERIFICACIÓN DE CALIBRACIÓN: 10.000 PARTIDAS x 3 SEMILLAS (42, 43, 44)")
    print(f"Configuración: reglas.yaml (Hash SHA256: {config.hash_sha256[:16]}...)")
    print(f"Inicio gato: {config.tablero.inicio_gato} | Prob rand gato: {config.gato.prob_movimiento_aleatorio}")
    print("=" * 80)

    for nombre_pol, pol_obj in politicas:
        print(f"\n>>> Evaluando política: '{nombre_pol}'...")
        resultados_semillas = []
        salidas_totales = 0
        total_evaluado = n_partidas_por_semilla * len(semillas)

        for s in semillas:
            res_s = simular_bloque_10k(env, nombre_pol, pol_obj, n_partidas_por_semilla, s)
            resultados_semillas.append(res_s)
            salidas_totales += res_s["salida_conteo"]
            print(
                f"  Semilla {s}: Salida = {res_s['salida_conteo']:4d}/{n_partidas_por_semilla} "
                f"({res_s['salida_pct']:5.2f}%) | Captura: {res_s['captura_pct']:5.2f}% | "
                f"Tiempo: {res_s['tiempo_agotado_pct']:5.2f}%"
            )

        pcts = [r["salida_pct"] for r in resultados_semillas]
        media_pct = float(np.mean(pcts))
        std_pct = float(np.std(pcts, ddof=1)) if len(pcts) > 1 else 0.0

        # Intervalo de confianza del 95% binomial agrupado (N = 30.000)
        p_pooled = salidas_totales / total_evaluado
        se_pooled = math.sqrt(p_pooled * (1.0 - p_pooled) / total_evaluado)
        ic_inf_binomial = max(0.0, (p_pooled - 1.96 * se_pooled) * 100.0)
        ic_sup_binomial = min(100.0, (p_pooled + 1.96 * se_pooled) * 100.0)

        # Intervalo de confianza del 95% con t-Student sobre las 3 corridas (df=2, t_crit=4.303)
        se_t = std_pct / math.sqrt(len(semillas))
        t_crit = 4.303
        ic_inf_t = max(0.0, media_pct - t_crit * se_t)
        ic_sup_t = min(100.0, media_pct + t_crit * se_t)

        reporte_completo["politicas"][nombre_pol] = {
            "corridas": {str(s): r for s, r in zip(semillas, resultados_semillas)},
            "salidas_totales": salidas_totales,
            "tasa_salida_media_pct": media_pct,
            "desviacion_estandar_pct": std_pct,
            "ic95_binomial_pct": [ic_inf_binomial, ic_sup_binomial],
            "ic95_student_pct": [ic_inf_t, ic_sup_t],
        }

        print(f"  --- RESUMEN '{nombre_pol}' ---")
        print(f"  Media tasa de salida       : {media_pct:6.2f}%")
        print(f"  Desviación estándar        : {std_pct:6.3f}%")
        print(f"  IC 95% Binomial (N=30.000) : [{ic_inf_binomial:5.2f}%, {ic_sup_binomial:5.2f}%]")
        print(f"  IC 95% t-Student (k=3)     : [{ic_inf_t:5.2f}%, {ic_sup_t:5.2f}%]")

        if nombre_pol == "Aleatoria":
            cumple_ic = ic_inf_binomial >= 0.50
            print(f"  ¿Cumple objetivo (IC inferior >= 0.5%)?: {'SÍ (VERIFICADO)' if cumple_ic else 'NO'}")

    # Guardar en resultados/
    ruta_guardado = Path("resultados/verificacion_calibracion_10k.json")
    with open(ruta_guardado, "w", encoding="utf-8") as f:
        json.dump(reporte_completo, f, indent=2, ensure_ascii=False)

    print(f"\nResultados detallados guardados en: {ruta_guardado}")
    return reporte_completo


if __name__ == "__main__":
    ejecutar_verificacion()

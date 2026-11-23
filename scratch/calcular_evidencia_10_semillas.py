"""
Script para calcular la evidencia estadística de Fase 9 sobre las 10 semillas oficiales de cada algoritmo
(1.000 partidas greedy por semilla, semillas de entorno 0 a 999).

Calcula y vuelca la media y desviación estándar ENTRE semillas de:
- pasos medios
- giros medios
- paso del primer giro
- distancia al gato en el primer giro
- tasa de salida (%)
- capturas (de 1.000 partidas)

Incluye la fila de pi* DP como referencia teórica ground truth.
Guarda el resultado en informe/animaciones/tabla_evidencia_10_semillas.csv.
"""

import csv
import json
import sys
from pathlib import Path

# Asegurar raíz del proyecto en sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def simular_1000_partidas_semilla(env, politica, num_partidas: int = 1000):
    """Simula num_partidas codiciosas (epsilon=0) con semillas de entorno 0..(num_partidas-1)."""
    pasos_list = []
    giros_list = []
    p_giro_list = []
    d_giro_list = []
    salidas = 0
    capturas = 0
    truncados = 0

    for s_env in range(num_partidas):
        obs, _ = env.reset(seed=s_env)
        terminado = False
        truncado = False
        paso = 0
        giros = 0
        primer_giro_paso = None
        primer_giro_dist = None

        while not (terminado or truncado):
            paso += 1
            s_idx = env.codificar_estado(obs)
            a = int(politica[s_idx])

            if a == 4:  # Girar paredes
                giros += 1
                if primer_giro_paso is None:
                    primer_giro_paso = paso
                    rm, cm = obs.pos_raton
                    rg, cg = obs.pos_gato
                    primer_giro_dist = abs(rm - rg) + abs(cm - cg)

            obs, r, terminado, truncado, info = env.step(a)

        pasos_list.append(paso)
        giros_list.append(giros)

        if primer_giro_paso is not None:
            p_giro_list.append(primer_giro_paso)
            d_giro_list.append(primer_giro_dist)

        tipo_fin = info.get("tipo_de_fin", "")
        if "salida" in tipo_fin.lower():
            salidas += 1
        elif "captura" in tipo_fin.lower():
            capturas += 1
        elif truncado:
            truncados += 1

    return {
        "partidas": num_partidas,
        "pasos_medio": float(np.mean(pasos_list)),
        "giros_medio": float(np.mean(giros_list)),
        "p_giro_medio": float(np.mean(p_giro_list)) if p_giro_list else 0.0,
        "d_giro_medio": float(np.mean(d_giro_list)) if d_giro_list else 0.0,
        "tasa_salida": (salidas / num_partidas) * 100.0,
        "capturas": capturas,
        "truncados": truncados,
    }


def main():
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)
    base_res = Path("resultados/nivel0")
    ruta_ref_dp = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")

    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    nombres_algo = {
        "qlearning": "Q-Learning",
        "sarsa": "SARSA",
        "montecarlo": "Monte Carlo",
    }

    print("=" * 95)
    print("FASE 9: EVALUACIÓN MASIVA DE 10 SEMILLAS x 1.000 PARTIDAS (SEMILLAS DE ENTORNO 0-999)")
    print("=" * 95)

    # 1. Simular pi* DP
    print("\n[1/4] Simulando 1.000 partidas para pi* DP (Referencia Ground Truth)...")
    pol_dp = np.load(ruta_ref_dp / "politica.npy")
    res_dp = simular_1000_partidas_semilla(env, pol_dp, num_partidas=1000)

    # 2. Simular cada algoritmo a través de sus 10 semillas
    metricas_por_algo = {}
    detalle_semillas = {}

    for idx_algo, algo in enumerate(algoritmos, start=2):
        print(f"\n[{idx_algo}/4] Evaluando {nombres_algo[algo]} (10 semillas x 1.000 partidas)...")
        metricas_por_algo[algo] = {
            "pasos_m": [],
            "giros_m": [],
            "p_giro_m": [],
            "d_giro_m": [],
            "tasa_salida": [],
            "capturas": [],
        }
        detalle_semillas[algo] = []

        for s in range(10):
            p_snap = base_res / algo / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz"
            snap_data = np.load(p_snap)
            if "politica" in snap_data:
                pol = snap_data["politica"]
            else:
                pol = np.argmax(snap_data["Q"], axis=1)

            res_s = simular_1000_partidas_semilla(env, pol, num_partidas=1000)
            res_s["semilla"] = s
            detalle_semillas[algo].append(res_s)

            metricas_por_algo[algo]["pasos_m"].append(res_s["pasos_medio"])
            metricas_por_algo[algo]["giros_m"].append(res_s["giros_medio"])
            metricas_por_algo[algo]["p_giro_m"].append(res_s["p_giro_medio"])
            metricas_por_algo[algo]["d_giro_m"].append(res_s["d_giro_medio"])
            metricas_por_algo[algo]["tasa_salida"].append(res_s["tasa_salida"])
            metricas_por_algo[algo]["capturas"].append(res_s["capturas"])

            print(f"  -> seed{s}: pasos={res_s['pasos_medio']:.2f}, giros={res_s['giros_medio']:.2f}, "
                  f"1er_giro_ep={res_s['p_giro_medio']:.2f}, d_gato={res_s['d_giro_medio']:.2f}, "
                  f"salida={res_s['tasa_salida']:.1f}%, caps={res_s['capturas']}")

    # 3. Calcular medias y desviaciones estándar ENTRE semillas
    resumen_filas = []

    # Fila de pi* DP
    resumen_filas.append({
        "algoritmo": "pi* DP (Referencia)",
        "semillas_evaluadas": 1,
        "pasos_medios_mean": res_dp["pasos_medio"],
        "pasos_medios_std": 0.0,
        "giros_medios_mean": res_dp["giros_medio"],
        "giros_medios_std": 0.0,
        "paso_primer_giro_mean": res_dp["p_giro_medio"],
        "paso_primer_giro_std": 0.0,
        "dist_gato_primer_giro_mean": res_dp["d_giro_medio"],
        "dist_gato_primer_giro_std": 0.0,
        "tasa_salida_mean": res_dp["tasa_salida"],
        "tasa_salida_std": 0.0,
        "capturas_mean": float(res_dp["capturas"]),
        "capturas_std": 0.0,
    })

    for algo in algoritmos:
        m = metricas_por_algo[algo]
        resumen_filas.append({
            "algoritmo": nombres_algo[algo],
            "semillas_evaluadas": 10,
            "pasos_medios_mean": float(np.mean(m["pasos_m"])),
            "pasos_medios_std": float(np.std(m["pasos_m"], ddof=1)),
            "giros_medios_mean": float(np.mean(m["giros_m"])),
            "giros_medios_std": float(np.std(m["giros_m"], ddof=1)),
            "paso_primer_giro_mean": float(np.mean(m["p_giro_m"])),
            "paso_primer_giro_std": float(np.std(m["p_giro_m"], ddof=1)),
            "dist_gato_primer_giro_mean": float(np.mean(m["d_giro_m"])),
            "dist_gato_primer_giro_std": float(np.std(m["d_giro_m"], ddof=1)),
            "tasa_salida_mean": float(np.mean(m["tasa_salida"])),
            "tasa_salida_std": float(np.std(m["tasa_salida"], ddof=1)),
            "capturas_mean": float(np.mean(m["capturas"])),
            "capturas_std": float(np.std(m["capturas"], ddof=1)),
        })

    # Imprimir tabla de evidencia agregada
    print("\n" + "=" * 125)
    print("TABLA OFICIAL DE EVIDENCIA ESTADÍSTICA (10 SEMILLAS x 1.000 PARTIDAS, ENTORNOS 0-999)")
    print("Métrica reportada: Media ± Desviación estándar ENTRE SEMILLAS")
    print("=" * 125)
    print(f"{'Algoritmo':<22} | {'Pasos Medios':^16} | {'Giros Medios':^15} | {'Paso 1er Giro':^16} | {'Dist Gato 1er Giro':^19} | {'Tasa Salida (%)':^17} | {'Capturas (/1k)':^15}")
    print("-" * 125)

    for r in resumen_filas:
        nom = r["algoritmo"]
        str_pasos = f"{r['pasos_medios_mean']:.2f} ± {r['pasos_medios_std']:.2f}"
        str_giros = f"{r['giros_medios_mean']:.2f} ± {r['giros_medios_std']:.2f}"
        str_pgiro = f"{r['paso_primer_giro_mean']:.2f} ± {r['paso_primer_giro_std']:.2f}"
        str_dgiro = f"{r['dist_gato_primer_giro_mean']:.2f} ± {r['dist_gato_primer_giro_std']:.2f}"
        str_salida = f"{r['tasa_salida_mean']:.2f}% ± {r['tasa_salida_std']:.2f}%"
        str_caps = f"{r['capturas_mean']:.1f} ± {r['capturas_std']:.1f}"

        # Para pi* mostrar referencia analítica exacta
        if "DP" in nom:
            str_pasos = f"{r['pasos_medios_mean']:.2f} (Ref)"
            str_giros = f"{r['giros_medios_mean']:.2f} (Ref)"
            str_pgiro = f"{r['paso_primer_giro_mean']:.2f} (Ref)"
            str_dgiro = f"{r['dist_gato_primer_giro_mean']:.2f} (Ref)"
            str_salida = f"{r['tasa_salida_mean']:.2f}% (Ref)"
            str_caps = f"{r['capturas_mean']:.1f} (0)"

        print(f"{nom:<22} | {str_pasos:^16} | {str_giros:^15} | {str_pgiro:^16} | {str_dgiro:^19} | {str_salida:^17} | {str_caps:^15}")
    print("=" * 125)

    # 4. Guardar CSV en informe/animaciones/tabla_evidencia_10_semillas.csv
    ruta_csv = Path("informe/animaciones/tabla_evidencia_10_semillas.csv")
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "algoritmo",
            "semillas_evaluadas",
            "partidas_por_semilla",
            "pasos_medios_mean",
            "pasos_medios_std",
            "giros_medios_mean",
            "giros_medios_std",
            "paso_primer_giro_mean",
            "paso_primer_giro_std",
            "dist_gato_primer_giro_mean",
            "dist_gato_primer_giro_std",
            "tasa_salida_mean_pct",
            "tasa_salida_std_pct",
            "capturas_mean_por_1000",
            "capturas_std_por_1000",
        ])
        for r in resumen_filas:
            writer.writerow([
                r["algoritmo"],
                r["semillas_evaluadas"],
                1000,
                f"{r['pasos_medios_mean']:.4f}",
                f"{r['pasos_medios_std']:.4f}",
                f"{r['giros_medios_mean']:.4f}",
                f"{r['giros_medios_std']:.4f}",
                f"{r['paso_primer_giro_mean']:.4f}",
                f"{r['paso_primer_giro_std']:.4f}",
                f"{r['dist_gato_primer_giro_mean']:.4f}",
                f"{r['dist_gato_primer_giro_std']:.4f}",
                f"{r['tasa_salida_mean']:.4f}",
                f"{r['tasa_salida_std']:.4f}",
                f"{r['capturas_mean']:.4f}",
                f"{r['capturas_std']:.4f}",
            ])

    print(f"\nArchivo guardado exitosamente: {ruta_csv}")


if __name__ == "__main__":
    main()

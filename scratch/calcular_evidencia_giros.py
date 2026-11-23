"""
Script para calcular la evidencia estadística sobre 1.000 partidas greedy por algoritmo (semillas de entorno 0 a 999).
Calcula y vuelca:
- Pasos medios (media ± desv)
- Giros medios (media ± desv)
- Paso medio del primer giro (media ± desv)
- Distancia al gato en el primer giro (media ± desv)
- Tasa de salida y capturas

Genera la tabla que constituye la evidencia estadística rigurosa frente a la cual
el GIF comparativo actúa únicamente como ilustración.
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


def simular_1000_partidas(env, politica, num_partidas: int = 1000):
    pasos_list = []
    giros_list = []
    paso_primer_giro_list = []
    dist_gato_primer_giro_list = []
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
            paso_primer_giro_list.append(primer_giro_paso)
            dist_gato_primer_giro_list.append(primer_giro_dist)

        tipo_fin = info.get("tipo_de_fin", "")
        if "salida" in tipo_fin.lower():
            salidas += 1
        elif "captura" in tipo_fin.lower():
            capturas += 1
        elif truncado:
            truncados += 1

    return {
        "partidas": num_partidas,
        "salidas": salidas,
        "capturas": capturas,
        "truncados": truncados,
        "tasa_salida": (salidas / num_partidas) * 100.0,
        "tasa_captura": (capturas / num_partidas) * 100.0,
        "pasos_m": float(np.mean(pasos_list)),
        "pasos_s": float(np.std(pasos_list, ddof=1)),
        "giros_m": float(np.mean(giros_list)),
        "giros_s": float(np.std(giros_list, ddof=1)),
        "primer_giro_paso_m": float(np.mean(paso_primer_giro_list)) if paso_primer_giro_list else 0.0,
        "primer_giro_paso_s": float(np.std(paso_primer_giro_list, ddof=1)) if len(paso_primer_giro_list) > 1 else 0.0,
        "primer_giro_dist_m": float(np.mean(dist_gato_primer_giro_list)) if dist_gato_primer_giro_list else 0.0,
        "primer_giro_dist_s": float(np.std(dist_gato_primer_giro_list, ddof=1)) if len(dist_gato_primer_giro_list) > 1 else 0.0,
        "pct_partidas_con_giro": (len(paso_primer_giro_list) / num_partidas) * 100.0,
    }


def main():
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)
    base_res = Path("resultados/nivel0")
    ruta_ref_dp = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")

    # Cargar politica optima DP si existe
    politicas = {}
    if (ruta_ref_dp / "politica.npy").exists():
        politicas["pi_star_dp"] = ("pi* DP (Referencia)", np.load(ruta_ref_dp / "politica.npy"))

    # Cargar politicas de semillas representativas
    semillas_rep = {"qlearning": 3, "sarsa": 0, "montecarlo": 2}
    for algo, s in semillas_rep.items():
        p_snap = base_res / algo / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz"
        data = np.load(p_snap)
        pol = data["politica"] if "politica" in data else np.argmax(data["Q"], axis=1)
        nom = f"{algo.capitalize()} (seed {s}, ilustrada en GIF)"
        politicas[f"{algo}_rep"] = (nom, pol)

    resultados = []
    print("=" * 80)
    print("EVIDENCIA ESTADÍSTICA: 1.000 PARTIDAS GREEDY (SEMILLAS DE ENTORNO 0-999)")
    print("=" * 80)

    for clave, (nombre, pol) in politicas.items():
        print(f"Simulando 1.000 partidas para {nombre}...")
        res = simular_1000_partidas(env, pol, num_partidas=1000)
        res["nombre"] = nombre
        resultados.append(res)

    # Imprimir tabla detallada
    print("\n" + "=" * 115)
    print(f"{'Algoritmo / Política':<35} | {'Pasos Medios':^16} | {'Giros Medios':^15} | {'Paso 1er Giro':^16} | {'Dist Gato 1er Giro':^18} | {'Salida %':^8}")
    print("-" * 115)
    for r in resultados:
        str_pasos = f"{r['pasos_m']:.2f} ± {r['pasos_s']:.2f}"
        str_giros = f"{r['giros_m']:.2f} ± {r['giros_s']:.2f}"
        str_p_giro = f"{r['primer_giro_paso_m']:.2f} ± {r['primer_giro_paso_s']:.2f}"
        str_d_giro = f"{r['primer_giro_dist_m']:.2f} ± {r['primer_giro_dist_s']:.2f}"
        str_salida = f"{r['tasa_salida']:.1f}%"
        print(f"{r['nombre']:<35} | {str_pasos:^16} | {str_giros:^15} | {str_p_giro:^16} | {str_d_giro:^18} | {str_salida:^8}")
    print("=" * 115)

    # Guardar CSV en informe/animaciones/
    ruta_csv = Path("informe/animaciones/tabla_evidencia_1000_partidas.csv")
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "algoritmo",
            "partidas",
            "pasos_medios",
            "pasos_std",
            "giros_medios",
            "giros_std",
            "paso_primer_giro_medio",
            "paso_primer_giro_std",
            "dist_gato_primer_giro_media",
            "dist_gato_primer_giro_std",
            "tasa_salida_pct",
            "tasa_captura_pct",
        ])
        for r in resultados:
            writer.writerow([
                r["nombre"],
                r["partidas"],
                f"{r['pasos_m']:.4f}",
                f"{r['pasos_s']:.4f}",
                f"{r['giros_m']:.4f}",
                f"{r['giros_s']:.4f}",
                f"{r['primer_giro_paso_m']:.4f}",
                f"{r['primer_giro_paso_s']:.4f}",
                f"{r['primer_giro_dist_m']:.4f}",
                f"{r['primer_giro_dist_s']:.4f}",
                f"{r['tasa_salida']:.2f}",
                f"{r['tasa_captura']:.2f}",
            ])
    print(f"\nTabla guardada exitosamente en: {ruta_csv}")


if __name__ == "__main__":
    main()

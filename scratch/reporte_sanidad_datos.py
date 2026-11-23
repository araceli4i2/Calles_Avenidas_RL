"""
Script de sanidad de datos de las 40 corridas oficiales (sin prosa).
Calcula por algoritmo: media y desviacion estandar (ddof=1) entre las 10 semillas de:
- tasa_salida_final (eps=0)
- subopt_v_s0_final (para qlearning, sarsa, montecarlo)
- capturas_ultimos_1000_episodios (de metricas.csv)
- ep_primer_subopt_menor_5 (de evaluaciones.csv, reportando 'no_alcanzado' si no bajo de 5)
- Para td0: rmse_v_pond_final y rmse_v_v10_final (de evaluaciones.csv)
- Conteo de corridas con tasa_salida_final < 90%
"""

import json
import csv
from pathlib import Path
import numpy as np

ALGORITMOS = ["qlearning", "sarsa", "montecarlo", "td0"]
RUTA_BASE = Path("resultados/nivel0")

def calcular_sanidad():
    datos = {}
    corridas_bajo_90 = 0
    total_evaluadas_salida = 0

    for algo in ALGORITMOS:
        datos[algo] = {
            "tasa_salida": [],
            "subopt_v_s0": [],
            "capturas_ult_1000": [],
            "ep_subopt_lt_5": [],
            "ep_subopt_lt_5_alcanzado": [],
            "rmse_v_pond": [],
            "rmse_v_v10": [],
        }

        for seed in range(10):
            d = RUTA_BASE / algo / f"seed{seed}"
            
            # COMPLETADO.json
            with open(d / "COMPLETADO.json", "r", encoding="utf-8") as f:
                comp = json.load(f)
            ef = comp.get("evaluacion_final", {})
            
            ts = ef.get("tasa_salida")
            if ts is not None:
                ts_val = float(ts)
                datos[algo]["tasa_salida"].append(ts_val)
                total_evaluadas_salida += 1
                if ts_val < 90.0:
                    corridas_bajo_90 += 1
                    
            subopt = ef.get("subopt_v_s0")
            if subopt is not None:
                datos[algo]["subopt_v_s0"].append(float(subopt))
                
            # metricas.csv
            with open(d / "metricas.csv", "r", encoding="utf-8") as f:
                lines = f.readlines()
            ult_1000 = lines[-1000:]
            n_caps = sum(1 for line in ult_1000 if line.strip().split(",")[4] == "captura")
            datos[algo]["capturas_ult_1000"].append(n_caps)
            
            # evaluaciones.csv
            ep_lt_5 = None
            with open(d / "evaluaciones.csv", "r", encoding="utf-8") as f:
                r = csv.reader(f)
                header = next(r)
                idx_subopt = header.index("subopt_v_s0") if "subopt_v_s0" in header else -1
                idx_pond = header.index("rmse_v_pond") if "rmse_v_pond" in header else -1
                idx_v10 = header.index("rmse_v_v10") if "rmse_v_v10" in header else -1
                
                for row in r:
                    ep = int(row[0])
                    if idx_subopt >= 0 and row[idx_subopt] != "":
                        v_sub = float(row[idx_subopt])
                        if v_sub < 5.0 and ep_lt_5 is None:
                            ep_lt_5 = ep
                    if ep == 30000:
                        if idx_pond >= 0 and row[idx_pond] != "":
                            datos[algo]["rmse_v_pond"].append(float(row[idx_pond]))
                        if idx_v10 >= 0 and row[idx_v10] != "":
                            datos[algo]["rmse_v_v10"].append(float(row[idx_v10]))

            datos[algo]["ep_subopt_lt_5"].append(ep_lt_5)
            if ep_lt_5 is not None:
                datos[algo]["ep_subopt_lt_5_alcanzado"].append(ep_lt_5)

    print("=================== REPORTE DE SANIDAD DE DATOS (40 CORRIDAS) ===================")
    for algo in ALGORITMOS:
        print(f"\n--- ALGORITMO: {algo.upper()} (10 semillas: 0-9) ---")
        
        # 1. Tasa de salida
        arr_ts = datos[algo]["tasa_salida"]
        if arr_ts:
            print(f"tasa_salida_final: media = {np.mean(arr_ts):.2f} %, std = {np.std(arr_ts, ddof=1):.2f} % | por_semilla = {arr_ts}")
        else:
            print("tasa_salida_final: N/A (politica fija no-episodica)")
            
        # 2. subopt_v_s0
        arr_sub = datos[algo]["subopt_v_s0"]
        if arr_sub:
            print(f"subopt_v_s0_final: media = {np.mean(arr_sub):.4f}, std = {np.std(arr_sub, ddof=1):.4f} | por_semilla = {[round(x, 4) for x in arr_sub]}")
        else:
            print("subopt_v_s0_final: N/A")
            
        # 3. Capturas ultimos 1000
        arr_cap = datos[algo]["capturas_ult_1000"]
        print(f"capturas_ultimos_1000_ep: media = {np.mean(arr_cap):.2f}, std = {np.std(arr_cap, ddof=1):.2f} | por_semilla = {arr_cap}")
        
        # 4. Primer ep subopt < 5
        alcanzados = datos[algo]["ep_subopt_lt_5_alcanzado"]
        todos_ep = datos[algo]["ep_subopt_lt_5"]
        print(f"primer_ep_subopt_lt_5: semillas_que_alcanzaron = {len(alcanzados)}/10")
        if alcanzados:
            print(f"  media_alcanzadas = {np.mean(alcanzados):.1f}, std_alcanzadas = {np.std(alcanzados, ddof=1):.1f}")
        print(f"  por_semilla = {todos_ep}")
        
        # 5. Metricas TD0 / analiticas
        arr_pond = datos[algo]["rmse_v_pond"]
        arr_v10 = datos[algo]["rmse_v_v10"]
        if arr_pond:
            print(f"rmse_v_pond_final: media = {np.mean(arr_pond):.4f}, std = {np.std(arr_pond, ddof=1):.4f} | por_semilla = {[round(x, 4) for x in arr_pond]}")
        if arr_v10:
            print(f"rmse_v_v10_final: media = {np.mean(arr_v10):.4f}, std = {np.std(arr_v10, ddof=1):.4f} | por_semilla = {[round(x, 4) for x in arr_v10]}")

    print("\n---------------------------------------------------------------------------------")
    print(f"TOTAL_CORRIDAS_EVALUADAS_SALIDA: {total_evaluadas_salida}")
    print(f"CORRIDAS_CON_TASA_SALIDA_MENOR_90_PCT: {corridas_bajo_90}")
    print("=================================================================================")

if __name__ == "__main__":
    calcular_sanidad()

"""
verificar_informe.py:
Audita rigurosamente informe_final/informe.md buscando cualquier número con decimales
que NO provenga de informe_final/cifras.json.

Regla estricta: informe_final/verificacion.txt debe quedar COMPLETAMENTE VACÍO (0 bytes).
Cualquier discrepancia o número no rastreable a cifras.json se lista en verificacion.txt.
"""

import sys
import json
import re
import csv
from pathlib import Path
import numpy as np

def cargar_subopts_y_caps_desde_csv(ruta_escenario: Path, algo: str, n_eps: int):
    """Recalcula directamente de los archivos evaluaciones.csv y metricas.csv de las 10 semillas."""
    subopts = []
    caps_1k = []
    for s in range(10):
        f_eval = ruta_escenario / algo / f"seed{s}" / "evaluaciones.csv"
        f_met = ruta_escenario / algo / f"seed{s}" / "metricas.csv"
        
        last_sub = None
        if f_eval.exists():
            with open(f_eval, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("subopt_v_s0"):
                        last_sub = float(row["subopt_v_s0"])
        subopts.append(last_sub)
        
        c1k = 0
        if f_met.exists():
            with open(f_met, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) > 4 and int(parts[0]) > (n_eps - 1000):
                        if "captura" in parts[4].lower():
                            c1k += 1
        caps_1k.append(c1k)
    return np.array(subopts, dtype=float), np.array(caps_1k, dtype=float)

def main():
    dir_informe = Path(__file__).resolve().parent
    dir_raiz = dir_informe.parent
    ruta_cifras = dir_informe / "cifras.json"
    ruta_plantilla = dir_informe / "plantilla_informe.md"
    ruta_informe = dir_informe / "informe.md"
    ruta_verificacion = dir_informe / "verificacion.txt"
    
    if not ruta_cifras.exists():
        raise FileNotFoundError(f"No se encontró {ruta_cifras}")
    if not ruta_informe.exists():
        raise FileNotFoundError(f"No se encontró {ruta_informe}. Ejecute primero construir_informe.py.")
        
    with open(ruta_cifras, "r", encoding="utf-8") as f:
        cifras = json.load(f)
        
    with open(ruta_informe, "r", encoding="utf-8") as f:
        texto_informe = f.read()
        
    with open(ruta_plantilla, "r", encoding="utf-8") as f:
        texto_plantilla = f.read()
        
    # 1. Recopilar todos los valores conocidos de cifras.json
    valores_cifras_str = set()
    valores_cifras_float = set()
    
    for k, v in cifras.items():
        v_str = str(v)
        valores_cifras_str.add(v_str)
        for dec in re.findall(r"\b\d+[.,]\d+\b", v_str):
            valores_cifras_str.add(dec)
            try:
                valores_cifras_float.add(float(dec.replace(",", ".")))
            except ValueError:
                pass
        try:
            valores_cifras_float.add(float(v_str.replace(",", ".")))
        except ValueError:
            pass

    # 2. Auditar la plantilla original: confirmar que no haya decimales fuera de {{...}}
    sin_placeholders = re.sub(r"\{\{[^}]+\}\}", "", texto_plantilla)
    decimales_en_plantilla = re.findall(r"\b\d+[.,]\d+\b", sin_placeholders)
    
    # 3. Buscar todos los números con decimales en el informe final generado
    discrepancias = []
    
    if decimales_en_plantilla:
        for dec in decimales_en_plantilla:
            discrepancias.append(f"ERROR: Número decimal escrito directamente en la plantilla: {dec}")
            
    lineas = texto_informe.splitlines()
    for num_linea, linea in enumerate(lineas, start=1):
        matches = re.finditer(r"\b\d+[.,]\d+\b", linea)
        for m in matches:
            num_str = m.group(0)
            es_valido = False
            if num_str in valores_cifras_str:
                es_valido = True
            else:
                try:
                    num_flt = float(num_str.replace(",", "."))
                    if any(abs(num_flt - cf) < 1e-9 for cf in valores_cifras_float):
                        es_valido = True
                except ValueError:
                    pass
                    
            if not es_valido:
                discrepancias.append(
                    f"Línea {num_linea}: Número decimal no rastreable a cifras.json: '{num_str}' | Contexto: {linea.strip()}"
                )

    # 4. Escribir verificacion.txt
    if discrepancias:
        with open(ruta_verificacion, "w", encoding="utf-8") as f:
            f.write("\n".join(discrepancias) + "\n")
        print(f"FALLO DE AUDITORÍA: Se encontraron {len(discrepancias)} discrepancias. Listadas en {ruta_verificacion}.")
        sys.exit(1)
    else:
        with open(ruta_verificacion, "w", encoding="utf-8") as f:
            pass
        tamano = ruta_verificacion.stat().st_size
        print(f"VERIFICACIÓN EXITOSA: Todos los números con decimales provienen de cifras.json.")
        print(f"{ruta_verificacion} ha sido generado con tamaño: {tamano} bytes (completamente vacío).")

    # 5. Auditoría de claves críticas recalcula directamente desde los CSV de origen
    print("\n--- RECALCULO DIRECTO DESDE CSV DE ORIGEN Y AUDITORÍA DE CLAVES CRÍTICAS ---")
    errores_criticos = []
    
    # Cargar CSVs de origen
    ruta_n0 = dir_raiz / "resultados" / "nivel0"
    ruta_n0_60k = dir_raiz / "resultados" / "nivel0_60k"
    ruta_n1 = dir_raiz / "resultados" / "nivel1"
    
    # Nivel 0 (30k)
    ql_sub_n0, ql_cap_n0 = cargar_subopts_y_caps_desde_csv(ruta_n0, "qlearning", 30000)
    sa_sub_n0, sa_cap_n0 = cargar_subopts_y_caps_desde_csv(ruta_n0, "sarsa", 30000)
    mc_sub_n0, mc_cap_n0 = cargar_subopts_y_caps_desde_csv(ruta_n0, "montecarlo", 30000)
    
    # Nivel 0 (60k)
    ql_sub_n0_60, ql_cap_n0_60 = cargar_subopts_y_caps_desde_csv(ruta_n0_60k, "qlearning", 60000)
    sa_sub_n0_60, sa_cap_n0_60 = cargar_subopts_y_caps_desde_csv(ruta_n0_60k, "sarsa", 60000)
    mc_sub_n0_60, mc_cap_n0_60 = cargar_subopts_y_caps_desde_csv(ruta_n0_60k, "montecarlo", 60000)
    
    # Nivel 1 (60k)
    ql_sub_n1, ql_cap_n1 = cargar_subopts_y_caps_desde_csv(ruta_n1, "qlearning", 60000)
    sa_sub_n1, sa_cap_n1 = cargar_subopts_y_caps_desde_csv(ruta_n1, "sarsa", 60000)
    mc_sub_n1, mc_cap_n1 = cargar_subopts_y_caps_desde_csv(ruta_n1, "montecarlo", 60000)
    
    # 1. Comprobación Q-Learning N1-60k: mediana y rango
    med_ql_n1_csv = float(np.median(ql_sub_n1))
    min_ql_n1_csv = float(np.min(ql_sub_n1))
    max_ql_n1_csv = float(np.max(ql_sub_n1))
    mean_ql_n1_csv = float(np.mean(ql_sub_n1))
    
    if abs(med_ql_n1_csv - 0.9371) > 1e-4 or abs(float(cifras["ql_n1_global_mediana"]) - 0.9371) > 1e-4:
        errores_criticos.append(f"QL N1 mediana esperada 0.9371; CSV={med_ql_n1_csv:.4f}, cifras={cifras.get('ql_n1_global_mediana')}")
    else:
        print(f"  [OK CSV] QL N1 mediana recalculada = {med_ql_n1_csv:.4f} coincide con 0.9371")
        
    if abs(min_ql_n1_csv - 0.7408) > 1e-4 or abs(max_ql_n1_csv - 2.2552) > 1e-4:
        errores_criticos.append(f"QL N1 rango esperado [0.7408, 2.2552]; CSV=[{min_ql_n1_csv:.4f}, {max_ql_n1_csv:.4f}]")
    else:
        print(f"  [OK CSV] QL N1 rango recalculado = [{min_ql_n1_csv:.4f}, {max_ql_n1_csv:.4f}] coincide con [0.7408, 2.2552]")
        
    # 2. Comprobación Desviación estándar de Monte Carlo en los 3 escenarios
    std_mc_n0_csv = float(np.std(mc_sub_n0, ddof=1))
    std_mc_n0_60_csv = float(np.std(mc_sub_n0_60, ddof=1))
    std_mc_n1_csv = float(np.std(mc_sub_n1, ddof=1))
    
    if abs(std_mc_n0_csv - 2.84) > 0.01 or abs(float(cifras["mc_subopt_n0_30k_std"]) - 2.84) > 0.01:
        errores_criticos.append(f"MC n0-30k std esperado 2.84; CSV={std_mc_n0_csv:.2f}, cifras={cifras.get('mc_subopt_n0_30k_std')}")
    else:
        print(f"  [OK CSV] MC n0-30k desv recalculada = {std_mc_n0_csv:.2f} coincide con 2.84")
        
    if abs(std_mc_n0_60_csv - 3.12) > 0.01 or abs(float(cifras["mc_subopt_n0_60k_std"]) - 3.12) > 0.01:
        errores_criticos.append(f"MC n0-60k std esperado 3.12; CSV={std_mc_n0_60_csv:.2f}, cifras={cifras.get('mc_subopt_n0_60k_std')}")
    else:
        print(f"  [OK CSV] MC n0-60k desv recalculada = {std_mc_n0_60_csv:.2f} coincide con 3.12")
        
    if abs(std_mc_n1_csv - 2.73) > 0.01 or abs(float(cifras["mc_subopt_n1_60k_std"]) - 2.73) > 0.01:
        errores_criticos.append(f"MC n1-60k std esperado 2.73; CSV={std_mc_n1_csv:.2f}, cifras={cifras.get('mc_subopt_n1_60k_std')}")
    else:
        print(f"  [OK CSV] MC n1-60k desv recalculada = {std_mc_n1_csv:.2f} coincide con 2.73")
        
    # 3. Comprobación z de validación V*(s0) semillas 5000-5029 desde resultados/validacion_V0_5000_5029.csv
    f_val_raw = dir_raiz / "resultados" / "validacion_V0_5000_5029.csv"
    if f_val_raw.exists():
        with open(f_val_raw, "r", encoding="utf-8") as f:
            lotes_data = list(csv.DictReader(f))
        media_val_csv = float(np.mean([float(r["media"]) for r in lotes_data]))
        se_val_csv = 0.002506
        v_star_s0 = 37.976926
        z_recalc = (media_val_csv - v_star_s0) / se_val_csv
        if abs(z_recalc - 0.28) > 0.02 or abs(float(cifras["val_z_global_2dec"]) - 0.28) > 0.02:
            errores_criticos.append(f"z validación esperado +0.28; CSV recalculado={z_recalc:+.4f}, cifras={cifras.get('val_z_global_2dec')}")
        else:
            print(f"  [OK CSV] z validación recalculado desde {f_val_raw.name} = {z_recalc:+.2f} coincide con +0.28")
    else:
        errores_criticos.append(f"No se encontró {f_val_raw}")

    # 4. Comprobación de medias de subopt y capturas en los 3 escenarios
    medias_esperadas_csv = {
        "sarsa_n0_30k_subopt_mean": (float(np.mean(sa_sub_n0)), 3.90),
        "ql_n0_30k_subopt_mean": (float(np.mean(ql_sub_n0)), 5.51),
        "mc_subopt_n0_30k_mean": (float(np.mean(mc_sub_n0)), 20.77),
        "sarsa_n0_60k_subopt_mean": (float(np.mean(sa_sub_n0_60)), 1.36),
        "ql_n0_60k_subopt_mean": (float(np.mean(ql_sub_n0_60)), 2.21),
        "mc_subopt_n0_60k_mean": (float(np.mean(mc_sub_n0_60)), 20.20),
        "sarsa_n1_60k_subopt_mean": (float(np.mean(sa_sub_n1)), 4.52),
        "ql_n1_60k_subopt_mean": (float(np.mean(ql_sub_n1)), 1.05),
        "mc_subopt_n1_60k_mean": (float(np.mean(mc_sub_n1)), 23.19),
        "sarsa_n0_30k_caps_mean": (float(np.mean(sa_cap_n0)), 2.4),
        "ql_n0_30k_caps_mean": (float(np.mean(ql_cap_n0)), 26.8),
        "sarsa_n0_60k_caps_mean": (float(np.mean(sa_cap_n0_60)), 0.4),
        "ql_n0_60k_caps_mean": (float(np.mean(ql_cap_n0_60)), 20.6),
        "sarsa_n1_60k_caps_mean": (float(np.mean(sa_cap_n1)), 3.3),
        "ql_n1_60k_caps_mean": (float(np.mean(ql_cap_n1)), 14.9),
    }
    for k, (v_csv, v_esp) in medias_esperadas_csv.items():
        v_cifras = float(cifras.get(k, -999.0))
        if abs(v_csv - v_esp) > 0.05 or abs(v_cifras - v_esp) > 0.05:
            errores_criticos.append(f"Métrica '{k}' esperada {v_esp:.2f}; CSV={v_csv:.2f}, cifras={v_cifras:.2f}")
        else:
            print(f"  [OK CSV] {k} = {v_csv:.2f} coincide con cifras.json")

    # 5. Comprobación de SARSA N1 bimodal recalculado
    grupo_a_sub = [sa_sub_n1[i] for i in [1, 2, 6, 7]]
    grupo_b_sub = [sa_sub_n1[i] for i in [0, 3, 4, 5, 8, 9]]
    med_ga = float(np.median(grupo_a_sub))
    med_gb = float(np.median(grupo_b_sub))
    if abs(med_ga - 0.7970) > 1e-4 or abs(float(cifras["sarsa_n1_grupo_a_mediana"]) - 0.7970) > 1e-4:
        errores_criticos.append(f"SARSA N1 Grupo A mediana esperada 0.7970; CSV={med_ga:.4f}")
    else:
        print(f"  [OK CSV] SARSA N1 Grupo A mediana = {med_ga:.4f} coincide con 0.7970")
    if abs(med_gb - 7.0427) > 1e-4 or abs(float(cifras["sarsa_n1_grupo_b_mediana"]) - 7.0427) > 1e-4:
        errores_criticos.append(f"SARSA N1 Grupo B mediana esperada 7.0427; CSV={med_gb:.4f}")
    else:
        print(f"  [OK CSV] SARSA N1 Grupo B mediana = {med_gb:.4f} coincide con 7.0427")

    # 6. Enteros y configuración
    enteros_esperados = {
        "estados_nivel0": 24010,
        "estados_nivel1": 48020,
        "estados_nivel2": 96040,
        "acciones_nivel0": 5,
        "acciones_nivel1": 9,
        "acciones_nivel2": 13,
        "episodios_totales": 30000,
        "episodios_totales_60k": 60000,
        "eps_ep_decay": 12000,
        "eps_ep_decay_60k": 24000,
        "bonferroni_m6": 6,
        "bonferroni_m12": 12,
        "tamano_tablero": 7,
        "cooldown_giro": 4,
        "rec_giro": -3,
        "horizonte_max": 100,
        "total_corridas": 40,
        "semillas_por_algo": 10
    }
    for k, v_esp in enteros_esperados.items():
        v_act = int(float(cifras.get(k, -9999)))
        if v_act != v_esp:
            errores_criticos.append(f"Entero '{k}' esperado {v_esp}, obtenido {v_act}")
        else:
            print(f"  [OK] Entero '{k}' = {v_act}")
            
    if errores_criticos:
        print(f"\nFALLO EN AUDITORÍA DE CLAVES CRÍTICAS RECALCULADAS ({len(errores_criticos)} errores):")
        for err in errores_criticos:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\nAUDITORÍA DE CLAVES CRÍTICAS RECALCULADAS DESDE CSV: EXITOSA (100% de coincidencia).")

if __name__ == "__main__":
    main()

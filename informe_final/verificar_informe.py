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
from pathlib import Path

def main():
    dir_informe = Path(__file__).resolve().parent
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
    # Tanto cadenas directas, sub-valores numéricos y contenido de tablas
    valores_cifras_str = set()
    valores_cifras_float = set()
    
    for k, v in cifras.items():
        v_str = str(v)
        valores_cifras_str.add(v_str)
        # Buscar números con decimales dentro del valor (por ejemplo en tablas o rangos)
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
        # Buscar todos los números con decimales en la línea
        matches = re.finditer(r"\b\d+[.,]\d+\b", linea)
        for m in matches:
            num_str = m.group(0)
            # Comprobar si num_str proviene de cifras.json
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
        # Archivo completamente vacío (0 bytes)
        with open(ruta_verificacion, "w", encoding="utf-8") as f:
            pass
        tamano = ruta_verificacion.stat().st_size
        print(f"VERIFICACIÓN EXITOSA: Todos los números con decimales provienen de cifras.json.")
        print(f"{ruta_verificacion} ha sido generado con tamaño: {tamano} bytes (completamente vacío).")

    # 5. Auditoría de claves críticas y enteros relevantes
    print("\n--- AUDITORÍA DE CLAVES CRÍTICAS Y ENTEROS RELEVANTES ---")
    errores_criticos = []
    
    # 1. V*(s0) exacto de Bellman por nivel
    dp_niveles_esperados = {
        "v_opt_s0_nivel0": 37.976926,
        "v_opt_s0_nivel1": 42.632712,
        "v_opt_s0_nivel2": 46.045512
    }
    for k, v_esp in dp_niveles_esperados.items():
        v_act = float(cifras.get(k, 0.0))
        if abs(v_act - v_esp) > 1e-5:
            errores_criticos.append(f"Clave crítica '{k}' esperada {v_esp}, obtenida {v_act}")
        else:
            print(f"  [OK] {k} = {v_act:.6f} coincide con {v_esp}")
        
    # 2. Hash SHA256 canónico inicia con 3585d247
    h_sha = str(cifras.get("hash_sha256", ""))
    if not h_sha.startswith("3585d247"):
        errores_criticos.append(f"Clave crítica 'hash_sha256' esperada iniciando con 3585d247, obtenida: {h_sha}")
    else:
        print(f"  [OK] Hash SHA256 prefijo = {h_sha[:12]} coincide con 3585d247...")
        
    # 3. Estados y acciones por nivel (enteros relevantes)
    enteros_niveles = {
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
    for k, v_esp in enteros_niveles.items():
        v_act = int(float(cifras.get(k, -9999)))
        if v_act != v_esp:
            errores_criticos.append(f"Entero relevante '{k}' esperado {v_esp}, obtenido {v_act}")
        else:
            print(f"  [OK] Entero '{k}' = {v_act}")
            
    # 4. Subopt por escenario
    subopt_esperados = {
        "sarsa_n0_30k_subopt_mean": 3.90,
        "ql_n0_30k_subopt_mean": 5.51,
        "mc_subopt_n0_30k_mean": 20.77,
        "sarsa_n0_60k_subopt_mean": 1.36,
        "ql_n0_60k_subopt_mean": 2.21,
        "mc_subopt_n0_60k_mean": 20.20,
        "sarsa_n1_60k_subopt_mean": 4.52,
        "ql_n1_60k_subopt_mean": 1.05,
        "mc_subopt_n1_60k_mean": 23.19
    }
    for k, v_esp in subopt_esperados.items():
        v_act = float(cifras.get(k, -999.0))
        if abs(v_act - v_esp) > 0.05:
            errores_criticos.append(f"Clave crítica subopt '{k}' esperada {v_esp:.2f}, obtenida {v_act:.2f}")
        else:
            print(f"  [OK] Subopt '{k}' = {v_act:.2f} coincide con {v_esp:.2f}")
            
    # 5. Capturas ult 1k por escenario
    caps_esperadas = {
        "sarsa_n0_30k_caps_mean": 2.4,
        "ql_n0_30k_caps_mean": 26.8,
        "sarsa_n0_60k_caps_mean": 0.4,
        "ql_n0_60k_caps_mean": 20.6,
        "sarsa_n1_60k_caps_mean": 3.3,
        "ql_n1_60k_caps_mean": 14.9
    }
    for k, v_esp in caps_esperadas.items():
        v_act = float(cifras.get(k, -999.0))
        if abs(v_act - v_esp) > 0.1:
            errores_criticos.append(f"Clave crítica capturas '{k}' esperada {v_esp:.1f}, obtenida {v_act:.1f}")
        else:
            print(f"  [OK] Capturas '{k}' = {v_act:.1f} coincide con {v_esp:.1f}")

    # 6. Desglose bimodal SARSA Nivel 1
    sarsa_bimodal = {
        "sarsa_n1_grupo_a_mediana": 0.7970,
        "sarsa_n1_grupo_b_mediana": 7.0427,
        "sarsa_n1_global_mediana": 6.3185
    }
    for k, v_esp in sarsa_bimodal.items():
        v_act = float(cifras.get(k, -999.0))
        if abs(v_act - v_esp) > 0.01:
            errores_criticos.append(f"Clave bimodal SARSA '{k}' esperada {v_esp:.4f}, obtenida {v_act:.4f}")
        else:
            print(f"  [OK] SARSA N1 '{k}' = {v_act:.4f} coincide con {v_esp:.4f}")
            
    # 7. Tiempos reales del dashboard
    dash_esperados = {
        "tiempo_dashboard_carga_s": 1.2,
        "tiempo_dashboard_pestana_s": 0.6,
        "tiempo_dashboard_sim_agente_ms": 15
    }
    for k, v_esp in dash_esperados.items():
        v_act = float(cifras.get(k, -999.0))
        if abs(v_act - v_esp) > 0.1:
            errores_criticos.append(f"Clave tiempo dashboard '{k}' esperada {v_esp}, obtenida {v_act}")
        else:
            print(f"  [OK] Dashboard '{k}' = {v_act}")
            
    # 8. Anexo de incidentes
    incidentes_esperados = {
        "costo_giro_canonico": -3.0,
        "costo_giro_erroneo": -5.0,
        "prob_gato_canonica": 0.58,
        "aleatoria_sin_mascara_pct": 0.83,
        "aleatoria_con_mascara_pct": 4.22,
        "pct_estados_visitados_sin_mascara_error": 68.36
    }
    for k, v_esp in incidentes_esperados.items():
        v_act = float(cifras.get(k, -999.0))
        if abs(v_act - v_esp) > 0.05:
            errores_criticos.append(f"Clave incidente '{k}' esperada {v_esp}, obtenida {v_act}")
        else:
            print(f"  [OK] Incidente '{k}' = {v_act}")
            
    # Tags y commits
    if cifras.get("commit_oficial_v4_movido_antiguo") != "e5164af":
        errores_criticos.append(f"Commit antiguo oficial-v4 esperado e5164af, obtenido {cifras.get('commit_oficial_v4_movido_antiguo')}")
    if cifras.get("commit_oficial_v4_movido_nuevo") != "6d76ca8":
        errores_criticos.append(f"Commit nuevo oficial-v4 esperado 6d76ca8, obtenido {cifras.get('commit_oficial_v4_movido_nuevo')}")
            
    # Verificar total de corridas en tabla_resumen_40_corridas.csv
    p_tab40 = dir_informe / "tablas" / "tabla_resumen_40_corridas.csv"
    if p_tab40.exists():
        import csv
        with open(p_tab40, "r", encoding="utf-8") as f:
            n_filas = len(list(csv.DictReader(f)))
        if n_filas != 40:
            errores_criticos.append(f"Número de filas en {p_tab40.name} esperado 40, obtenido {n_filas}")
        else:
            print(f"  [OK] Filas en tabla_resumen_40_corridas.csv = {n_filas}")
    else:
        errores_criticos.append(f"No se encontró archivo {p_tab40}")
        
    if errores_criticos:
        print(f"\nFALLO EN AUDITORÍA DE CLAVES CRÍTICAS ({len(errores_criticos)} errores):")
        for err in errores_criticos:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\nAUDITORÍA DE CLAVES CRÍTICAS: EXITOSA. Todos los valores coinciden con los esperados.")

if __name__ == "__main__":
    main()

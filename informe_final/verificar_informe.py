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
    
    # 1. V*(s0) == 37.976926
    v_s0 = float(cifras.get("v_opt_s0", cifras.get("v_star_s0", 0.0)))
    if abs(v_s0 - 37.976926) > 1e-5:
        errores_criticos.append(f"Clave crítica V*(s0) esperada 37.976926, obtenida: {v_s0}")
    else:
        print(f"  [OK] V*(s0) = {v_s0:.6f} coincide con 37.976926")
        
    # 2. Hash SHA256 inicia con 3585d247
    h_sha = str(cifras.get("hash_sha256", ""))
    if not h_sha.startswith("3585d247"):
        errores_criticos.append(f"Clave crítica 'hash_sha256' esperada iniciando con 3585d247, obtenida: {h_sha}")
    else:
        print(f"  [OK] Hash SHA256 prefijo = {h_sha[:12]} coincide con 3585d247...")
        
    # 3. 24.010 estados
    n_est = int(cifras.get("num_estados", 0))
    if n_est != 24010:
        errores_criticos.append(f"Clave crítica 'num_estados' esperada 24010, obtenida: {n_est}")
    else:
        print(f"  [OK] Número de estados = {n_est} coincide con 24.010")
        
    # 4. Subopt: SARSA 3.90, QL 5.51, MC 20.77
    s_sarsa = float(cifras.get("sarsa_subopt_mean", 0.0))
    s_ql = float(cifras.get("ql_subopt_mean", 0.0))
    s_mc = float(cifras.get("mc_subopt_mean", 0.0))
    if abs(s_sarsa - 3.90) > 0.01:
        errores_criticos.append(f"Clave crítica 'sarsa_subopt_mean' esperada 3.90, obtenida: {s_sarsa}")
    else:
        print(f"  [OK] Subopt SARSA = {s_sarsa:.2f} coincide con 3.90")
        
    if abs(s_ql - 5.51) > 0.01:
        errores_criticos.append(f"Clave crítica 'ql_subopt_mean' esperada 5.51, obtenida: {s_ql}")
    else:
        print(f"  [OK] Subopt Q-Learning = {s_ql:.2f} coincide con 5.51")
        
    if abs(s_mc - 20.77) > 0.01:
        errores_criticos.append(f"Clave crítica 'mc_subopt_mean' esperada 20.77, obtenida: {s_mc}")
    else:
        print(f"  [OK] Subopt Monte Carlo = {s_mc:.2f} coincide con 20.77")
        
    # 5. Capturas finales (últimos 1000): SARSA 2.4, QL 26.8, MC 3.7
    c_sarsa = float(cifras.get("sarsa_caps_ult1k_mean", -1))
    c_ql = float(cifras.get("ql_caps_ult1k_mean", -1))
    c_mc = float(cifras.get("mc_caps_ult1k_mean", -1))
    if abs(c_sarsa - 2.4) > 0.01:
        errores_criticos.append(f"Clave crítica 'sarsa_caps_ult1k_mean' esperada 2.4, obtenida: {c_sarsa}")
    else:
        print(f"  [OK] Capturas finales SARSA = {c_sarsa:.1f} coincide con 2.4")
        
    if abs(c_ql - 26.8) > 0.01:
        errores_criticos.append(f"Clave crítica 'ql_caps_ult1k_mean' esperada 26.8, obtenida: {c_ql}")
    else:
        print(f"  [OK] Capturas finales Q-Learning = {c_ql:.1f} coincide con 26.8")
        
    if abs(c_mc - 3.7) > 0.01:
        errores_criticos.append(f"Clave crítica 'mc_caps_ult1k_mean' esperada 3.7, obtenida: {c_mc}")
    else:
        print(f"  [OK] Capturas finales Monte Carlo = {c_mc:.1f} coincide con 3.7")
        
    # 6. MC evidencia de salida: 98.57% ± 0.70%
    mc_sal_mean = float(cifras.get("mc_evid_salida_mean", 0.0))
    mc_sal_std = float(cifras.get("mc_evid_salida_std", 0.0))
    if abs(mc_sal_mean - 98.57) > 0.01 or abs(mc_sal_std - 0.70) > 0.01:
        errores_criticos.append(f"Clave crítica MC evidencia salida esperada 98.57% ± 0.70%, obtenida: {mc_sal_mean}% ± {mc_sal_std}%")
    else:
        print(f"  [OK] MC evidencia salida codiciosa = {mc_sal_mean:.2f}% ± {mc_sal_std:.2f}% coincide con 98.57% ± 0.70%")

    # 7. Enteros relevantes
    enteros_esperados = {
        "num_estados": 24010,
        "episodios_totales": 30000,
        "eps_ep_decay": 12000,
        "tamano_tablero": 7,
        "num_acciones": 5,
        "cooldown_giro": 4,
        "rec_giro": -3,
        "horizonte_max": 100,
        "total_corridas": 40,
        "semillas_por_algo": 10
    }
    for k, v_esp in enteros_esperados.items():
        v_act = int(float(cifras.get(k, -9999)))
        if v_act != v_esp:
            errores_criticos.append(f"Entero relevante '{k}' esperado {v_esp}, obtenido {v_act}")
        else:
            print(f"  [OK] Entero '{k}' = {v_act}")
            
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

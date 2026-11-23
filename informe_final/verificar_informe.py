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

if __name__ == "__main__":
    main()

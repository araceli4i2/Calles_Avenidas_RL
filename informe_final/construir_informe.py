"""
construir_informe.py:
Construye informe_final/informe.md a partir de informe_final/plantilla_informe.md
sustituyendo todos los marcadores {{clave}} con los valores calculados en informe_final/cifras.json.

Regla estricta: Si falta alguna clave o queda algún marcador sin sustituir, el script falla.
"""

import sys
import json
import re
from pathlib import Path

def main():
    dir_informe = Path(__file__).resolve().parent
    ruta_cifras = dir_informe / "cifras.json"
    ruta_plantilla = dir_informe / "plantilla_informe.md"
    ruta_salida = dir_informe / "informe.md"
    
    if not ruta_cifras.exists():
        raise FileNotFoundError(f"No se encontró {ruta_cifras}. Ejecute primero generar_cifras.py.")
    if not ruta_plantilla.exists():
        raise FileNotFoundError(f"No se encontró {ruta_plantilla}.")
        
    with open(ruta_cifras, "r", encoding="utf-8") as f:
        cifras = json.load(f)
        
    with open(ruta_plantilla, "r", encoding="utf-8") as f:
        plantilla = f.read()
        
    # Extraer todas las claves de la plantilla
    claves_encontradas = re.findall(r"\{\{([^}]+)\}\}", plantilla)
    claves_unicas = sorted(list(set(claves_encontradas)))
    
    print(f"Total de marcadores encontrados en la plantilla: {len(claves_encontradas)} ({len(claves_unicas)} únicos)")
    
    # Comprobar si falta alguna clave
    faltantes = [k for k in claves_unicas if k not in cifras]
    if faltantes:
        raise ValueError(f"ERROR FATAL: Faltan las siguientes {len(faltantes)} claves en cifras.json:\n{faltantes}")
        
    # Realizar la sustitución
    informe = plantilla
    for k in claves_unicas:
        valor = str(cifras[k])
        # Reemplazar exactamente {{k}}
        informe = informe.replace(f"{{{{{k}}}}}", valor)
        
    # Verificar que no queden marcadores sin sustituir
    restantes = re.findall(r"\{\{([^}]+)\}\}", informe)
    if restantes:
        raise ValueError(f"ERROR: Quedaron marcadores sin sustituir en el informe generado: {restantes}")
        
    # Escribir informe final
    with open(ruta_salida, "w", encoding="utf-8") as f:
        f.write(informe)
        
    print(f"Informe construido exitosamente en: {ruta_salida}")
    print(f"Tamaño del informe generado: {len(informe)} caracteres, {len(informe.splitlines())} líneas.")

if __name__ == "__main__":
    main()

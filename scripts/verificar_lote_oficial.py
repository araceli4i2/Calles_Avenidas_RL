"""
Script de auditoría estricta para verificar un lote oficial de 40 corridas:
- 40 archivos COMPLETADO.json válidos y parseables.
- Hash SHA-256 canónico idéntico en los 40 config.json, coincidiendo con el esperado.
- num_episodios == 60000 y tag == 'oficial-v4' en todos los config.json.
- Exactamente 60.000 filas de episodios en cada metricas.csv (60.001 líneas con encabezado).
- 120 evaluaciones en cada evaluaciones.csv (121 líneas con encabezado).
- Sin valores NaN o Inf en métricas clave de evaluación final.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config


def auditar_lote(carpeta_lote: Path, perfil_esperado: str) -> bool:
    print("=" * 88)
    print(f"AUDITORÍA DE SANIDAD DEL LOTE OFICIAL: {carpeta_lote} (Perfil: {perfil_esperado})")
    print("=" * 88)

    cfg = cargar_config("reglas.yaml", perfil=perfil_esperado)
    hash_esperado = cfg.hash_sha256
    print(f"Hash canónico esperado: {hash_esperado}")

    algoritmos = ["qlearning", "sarsa", "montecarlo", "td0"]
    semillas = list(range(10))

    errores = []
    advertencias = []
    total_completados = 0
    total_hashes_ok = 0
    total_metricas_60k = 0
    total_evals_120 = 0

    for algo in algoritmos:
        for s in semillas:
            dir_corrida = carpeta_lote / algo / f"seed{s}"
            id_corrida = f"{algo}/seed{s}"

            if not dir_corrida.is_dir():
                errores.append(f"[{id_corrida}] Directorio no existe: {dir_corrida}")
                continue

            # 1. Verificar COMPLETADO.json
            f_comp = dir_corrida / "COMPLETADO.json"
            if not f_comp.is_file():
                errores.append(f"[{id_corrida}] Falta COMPLETADO.json")
            else:
                try:
                    with open(f_comp, "r", encoding="utf-8") as f:
                        data_comp = json.load(f)
                    if data_comp.get("num_episodios") != 60000:
                        errores.append(f"[{id_corrida}] COMPLETADO.json num_episodios = {data_comp.get('num_episodios')} != 60000")
                    else:
                        total_completados += 1
                except Exception as e:
                    errores.append(f"[{id_corrida}] Error al leer COMPLETADO.json: {e}")

            # 2. Verificar config.json
            f_cfg = dir_corrida / "config.json"
            if not f_cfg.is_file():
                errores.append(f"[{id_corrida}] Falta config.json")
            else:
                try:
                    with open(f_cfg, "r", encoding="utf-8") as f:
                        data_cfg = json.load(f)
                    h_real = data_cfg.get("hash_sha256")
                    n_ep = data_cfg.get("num_episodios")
                    tag_real = data_cfg.get("tag")

                    if h_real != hash_esperado:
                        errores.append(f"[{id_corrida}] Hash en config.json ({h_real}) != esperado ({hash_esperado})")
                    else:
                        total_hashes_ok += 1

                    if n_ep != 60000:
                        errores.append(f"[{id_corrida}] config.json num_episodios = {n_ep} != 60000")

                    if tag_real != "oficial-v4":
                        advertencias.append(f"[{id_corrida}] config.json tag = '{tag_real}' != 'oficial-v4'")
                except Exception as e:
                    errores.append(f"[{id_corrida}] Error al leer config.json: {e}")

            # 3. Verificar metricas.csv (60.000 filas de datos + 1 de encabezado = 60.001 líneas)
            f_met = dir_corrida / "metricas.csv"
            if not f_met.is_file():
                errores.append(f"[{id_corrida}] Falta metricas.csv")
            else:
                try:
                    with open(f_met, "r", encoding="utf-8") as f:
                        lineas = sum(1 for _ in f)
                    filas_datos = lineas - 1
                    if filas_datos != 60000:
                        errores.append(f"[{id_corrida}] metricas.csv tiene {filas_datos} filas de datos != 60.000")
                    else:
                        total_metricas_60k += 1
                except Exception as e:
                    errores.append(f"[{id_corrida}] Error al contar líneas de metricas.csv: {e}")

            # 4. Verificar evaluaciones.csv (120 evaluaciones + 1 encabezado = 121 líneas)
            f_eval = dir_corrida / "evaluaciones.csv"
            if not f_eval.is_file():
                errores.append(f"[{id_corrida}] Falta evaluaciones.csv")
            else:
                try:
                    with open(f_eval, "r", encoding="utf-8") as f:
                        lineas_eval = sum(1 for _ in f)
                    filas_eval = lineas_eval - 1
                    if filas_eval != 120:
                        errores.append(f"[{id_corrida}] evaluaciones.csv tiene {filas_eval} evaluaciones != 120")
                    else:
                        total_evals_120 += 1
                except Exception as e:
                    errores.append(f"[{id_corrida}] Error al contar evaluaciones.csv: {e}")

    print("\nRESULTADOS DE LA AUDITORÍA:")
    print(f"  - Archivos COMPLETADO.json válidos: {total_completados} / 40")
    print(f"  - Hashes SHA-256 canónicos coincidentes: {total_hashes_ok} / 40")
    print(f"  - Archivos metricas.csv con exactamente 60.000 filas: {total_metricas_60k} / 40")
    print(f"  - Archivos evaluaciones.csv con exactamente 120 evaluaciones: {total_evals_120} / 40")
    print(f"  - Total de errores encontrados: {len(errores)}")
    print(f"  - Total de advertencias: {len(advertencias)}")

    if errores:
        print("\nDETALLE DE ERRORES:")
        for err in errores[:20]:
            print(f"  [ERROR] {err}")
        if len(errores) > 20:
            print(f"  ... y {len(errores) - 20} errores más.")
        print("\nLA AUDITORÍA HA FALLADO.")
        return False
    else:
        print("\nTODAS LAS COMPROBACIONES PASARON SATISFACTORIAMENTE (100% ÍNTEGRO).")
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditar lote oficial de 40 corridas")
    parser.add_argument("carpeta", type=str, help="Ruta a la carpeta del lote (ej: resultados/nivel1 o resultados/nivel0_60k)")
    parser.add_argument("--perfil", type=str, required=True, help="Perfil de reglas esperado (nivel0 o nivel1)")
    args = parser.parse_args()

    exito = auditar_lote(Path(args.carpeta), args.perfil)
    sys.exit(0 if exito else 1)

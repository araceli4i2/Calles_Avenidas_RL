"""
Script de verificacion automatizada post-ejecucion oficial (Fase 5 -> Pre-Fase 6).
Verifica:
1. 40 corridas con COMPLETADO.json valido y 30.000 episodios.
2. Mismo hash sha256 canonico en todos los config.json.
3. Ninguna corrida corto a medias (verificacion de integridad en metricas.csv y evaluaciones.csv).
Sin conclusiones en prosa.
"""

import json
import csv
from pathlib import Path

HASH_ESPERADO = "3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d"
ALGORITMOS = ["qlearning", "sarsa", "montecarlo", "td0"]
SEMILLAS = list(range(10))
NUM_EPISODIOS_ESPERADO = 30000

def verificar():
    ruta_nivel0 = Path("resultados") / "nivel0"
    total_esperado = len(ALGORITMOS) * len(SEMILLAS)
    
    completados_ok = 0
    hashes_ok = 0
    metricas_ok = 0
    evaluaciones_ok = 0
    
    detalles = []
    
    for algo in ALGORITMOS:
        for seed in SEMILLAS:
            dir_corrida = ruta_nivel0 / algo / f"seed{seed}"
            chk_completado = False
            chk_hash = False
            chk_metricas = False
            chk_eval = False
            
            # 1. COMPLETADO.json
            f_comp = dir_corrida / "COMPLETADO.json"
            if f_comp.exists():
                try:
                    with open(f_comp, "r", encoding="utf-8") as f:
                        data_c = json.load(f)
                    if data_c.get("num_episodios") == NUM_EPISODIOS_ESPERADO:
                        chk_completado = True
                        completados_ok += 1
                except Exception:
                    pass
            
            # 2. config.json
            f_cfg = dir_corrida / "config.json"
            if f_cfg.exists():
                try:
                    with open(f_cfg, "r", encoding="utf-8") as f:
                        data_cfg = json.load(f)
                    h = data_cfg.get("hash_sha256")
                    if h == HASH_ESPERADO:
                        chk_hash = True
                        hashes_ok += 1
                except Exception:
                    pass
            
            # 3. metricas.csv
            f_met = dir_corrida / "metricas.csv"
            if f_met.exists():
                try:
                    with open(f_met, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    # 30000 filas de episodios (con o sin encabezado)
                    if len(lines) in (NUM_EPISODIOS_ESPERADO, NUM_EPISODIOS_ESPERADO + 1):
                        last_line = lines[-1].strip().split(",")
                        if int(last_line[0]) == NUM_EPISODIOS_ESPERADO:
                            chk_metricas = True
                            metricas_ok += 1
                except Exception:
                    pass
            
            # 4. evaluaciones.csv
            f_eval = dir_corrida / "evaluaciones.csv"
            if f_eval.exists():
                try:
                    with open(f_eval, "r", encoding="utf-8") as f:
                        lines_e = f.readlines()
                    if len(lines_e) > 1:
                        last_e = lines_e[-1].strip().split(",")
                        if int(last_e[0]) == NUM_EPISODIOS_ESPERADO:
                            chk_eval = True
                            evaluaciones_ok += 1
                except Exception:
                    pass
            
            detalles.append({
                "algo": algo,
                "seed": seed,
                "completado": chk_completado,
                "hash": chk_hash,
                "metricas_30k": chk_metricas,
                "eval_30k": chk_eval,
            })
            
    print("=== REPORTE DE VERIFICACION AUTOMATIZADA DE CORRIDAS OFICIALES ===")
    print(f"Total corridas esperadas: {total_esperado}")
    print(f"Corridas con COMPLETADO.json valido (30k ep): {completados_ok} / {total_esperado}")
    print(f"Corridas con hash canonico identico: {hashes_ok} / {total_esperado}")
    print(f"Corridas con metricas.csv completo (30.000 ep): {metricas_ok} / {total_esperado}")
    print(f"Corridas con evaluaciones.csv completo (ep 30.000): {evaluaciones_ok} / {total_esperado}")
    
    todas_completas = (
        completados_ok == total_esperado and
        hashes_ok == total_esperado and
        metricas_ok == total_esperado and
        evaluaciones_ok == total_esperado
    )
    print(f"ESTADO_GLOBAL_CORRIDAS_OFICIALES: {'EXITO_TOTAL' if todas_completas else 'FALLO'}")
    
    if not todas_completas:
        print("\nDetalle de corridas con fallo:")
        for d in detalles:
            if not (d["completado"] and d["hash"] and d["metricas_30k"] and d["eval_30k"]):
                print(d)

if __name__ == "__main__":
    verificar()

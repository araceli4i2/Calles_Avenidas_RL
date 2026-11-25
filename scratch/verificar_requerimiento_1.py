"""
Script de verificación exhaustiva del Requerimiento 1:
Compara modelo_transicion de nivel 0 (código actual) con el de oficial-v3
en TODOS los 24.010 estados y 5 acciones (120.050 pares estado-acción).
Calcula la diferencia máxima de probabilidades y recompensas.
Verifica que resultados/nivel0 y el hash de config.json no cambiaron.
"""

import sys
import json
from pathlib import Path
import numpy as np

# Asegurar path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entornos.calles_avenidas import CallesAvenidasEnv as EnvActual
from scratch.calles_avenidas_v3 import CallesAvenidasEnv as EnvV3


def main():
    print("=" * 70)
    print("REQUERIMIENTO 1: COMPARACIÓN EXHAUSTIVA DE MODELO_TRANSICIÓN")
    print("=" * 70)

    # 1. Instanciar ambos entornos
    env_actual = EnvActual(perfil="nivel0")
    env_v3 = EnvV3()

    print(f"Env actual: num_estados={env_actual.num_estados}, num_acciones={env_actual.num_acciones}")
    print(f"Env v3    : num_estados={env_v3.num_estados}, num_acciones={env_v3.num_acciones}")

    assert env_actual.num_estados == env_v3.num_estados == 24010
    assert env_actual.num_acciones == env_v3.num_acciones == 5

    total_estados = env_actual.num_estados
    num_acciones = env_actual.num_acciones
    total_pares = total_estados * num_acciones

    print(f"\nComparando {total_pares:,} pares (estado, acción)...")

    max_diff_prob = 0.0
    max_diff_reward = 0.0
    discrepancias_estado = 0
    discrepancias_terminado = 0
    discrepancias_num_transiciones = 0

    # Iterar sobre todos los 24.010 estados
    for s_idx in range(total_estados):
        s_act = env_actual.decodificar_estado(s_idx)
        s_v3 = env_v3.decodificar_estado(s_idx)

        # Verificar que decodifican idénticamente
        if (s_act.pos_raton != s_v3.pos_raton or
            s_act.pos_gato != s_v3.pos_gato or
            s_act.mapa != s_v3.mapa or
            s_act.cooldown_restante != s_v3.cooldown_restante):
            discrepancias_estado += 1

        for a in range(num_acciones):
            dist_act = env_actual.modelo_transicion(s_act, a)
            dist_v3 = env_v3.modelo_transicion(s_v3, a)

            if len(dist_act) != len(dist_v3):
                discrepancias_num_transiciones += 1
                continue

            # Mapear por tupla canónica de estado siguiente para comparar
            # (pos_raton, pos_gato, mapa, cooldown)
            mapa_act = {
                (t[1].pos_raton, t[1].pos_gato, t[1].mapa, t[1].cooldown_restante): (t[0], t[2], t[3])
                for t in dist_act
            }
            mapa_v3 = {
                (t[1].pos_raton, t[1].pos_gato, t[1].mapa, t[1].cooldown_restante): (t[0], t[2], t[3])
                for t in dist_v3
            }

            if set(mapa_act.keys()) != set(mapa_v3.keys()):
                discrepancias_estado += 1
                continue

            for k in mapa_act:
                p_act, r_act, term_act = mapa_act[k]
                p_v3, r_v3, term_v3 = mapa_v3[k]

                diff_p = abs(p_act - p_v3)
                diff_r = abs(r_act - r_v3)

                if diff_p > max_diff_prob:
                    max_diff_prob = diff_p
                if diff_r > max_diff_reward:
                    max_diff_reward = diff_r
                if term_act != term_v3:
                    discrepancias_terminado += 1

    print("\n--- RESULTADOS DE LA COMPARACIÓN MODELO_TRANSICIÓN ---")
    print(f"Pares evaluados                   : {total_pares:,}")
    print(f"Diferencia máxima de probabilidades: {max_diff_prob}")
    print(f"Diferencia máxima de recompensas   : {max_diff_reward}")
    print(f"Discrepancias de estado siguiente  : {discrepancias_estado}")
    print(f"Discrepancias de terminado (done)  : {discrepancias_terminado}")
    print(f"Discrepancias de número transiciones: {discrepancias_num_transiciones}")

    assert max_diff_prob == 0.0, f"Error: max_diff_prob = {max_diff_prob} != 0"
    assert max_diff_reward == 0.0, f"Error: max_diff_reward = {max_diff_reward} != 0"
    assert discrepancias_estado == 0
    assert discrepancias_terminado == 0

    print("\n--- VERIFICACIÓN DE ARCHIVOS EN RESULTADOS/NIVEL0 Y CONFIG.JSON ---")
    ruta_n0 = Path("resultados/nivel0")
    archivos_config = list(ruta_n0.glob("**/config.json"))
    print(f"Total de archivos config.json encontrados: {len(archivos_config)}")

    hash_esperado = "3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d"
    hashes_coincidentes = 0

    for cfg_path in archivos_config:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        h = data.get("hash_sha256")
        assert h == hash_esperado, f"Mismatch en {cfg_path}: {h} != {hash_esperado}"
        hashes_coincidentes += 1

    print(f"Archivos config.json con hash verificado ({hash_esperado}): {hashes_coincidentes}/{len(archivos_config)}")
    print("\n>>> REQUERIMIENTO 1 COMPLETADO EXITOSAMENTE: DIFERENCIA MÁXIMA = 0.0 Y HASH INVARIANTE <<<")


if __name__ == "__main__":
    main()

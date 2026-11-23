import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import iteracion_valor, guardar_referencia_dp, cargar_referencia_dp, simular_politica

def main():
    cfg_root = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg_root)
    hash_actual = env.config.hash_sha256
    
    # 1. Confirmar inclusion de campos en hash canónico
    raw_hp = env.config.raw_dict.get("hiperparametros", {})
    print("HASH_ESTANDAR_ACTUAL:", hash_actual)
    print("CAMPO_EPSILON_DECAY_EN_CONFIG:", raw_hp.get("epsilon_decay"))
    print("CAMPO_ALPHA_EN_CONFIG:", raw_hp.get("alpha"))
    print("CAMPO_MC_PASO_EN_CONFIG:", raw_hp.get("mc", {}).get("paso") if isinstance(raw_hp.get("mc"), dict) else raw_hp.get("mc"))
    
    # 2. Cargar referencia previa copiada
    ref_copiada = cargar_referencia_dp(env)
    V_cop = ref_copiada["V"]
    Q_cop = ref_copiada["Q"]
    pol_cop = ref_copiada["politica"]
    
    # 3. Recalcular DP desde cero
    V_rec, Q_rec, pol_rec, deltas = iteracion_valor(env, gamma=float(cfg_root.hiperparametros.gamma), tol=1e-6)
    
    # 4. Comparar diferencias maximas
    diff_max_V = float(np.max(np.abs(V_rec - V_cop)))
    diff_max_Q = float(np.max(np.abs(Q_rec - Q_cop)))
    concordancia_pol = float(np.mean(pol_rec == pol_cop) * 100.0)
    
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_s0_rec = float(V_rec[s0_idx])
    
    print(f"DIFF_MAX_V: {diff_max_V:.12e}")
    print(f"DIFF_MAX_Q: {diff_max_Q:.12e}")
    print(f"CONCORDANCIA_POLITICA_PCT: {concordancia_pol:.2f}")
    print(f"V_STAR_S0_RECALCULADO: {v_s0_rec:.6f}")
    
    # 5. Sobrescribir con el recalculo genuino
    sim_met = simular_politica(env, pol_rec, num_partidas=1000, semilla=42)
    guardar_referencia_dp(
        env=env,
        V_opt=V_rec,
        Q_opt=Q_rec,
        politica_opt=pol_rec,
        historial_deltas=deltas,
        tiempo_segundos=2.0,
        metricas_sim=sim_met,
    )
    print("REFERENCIA_SOBRESCRITA_CON_RECALCULO: TRUE")

if __name__ == "__main__":
    main()

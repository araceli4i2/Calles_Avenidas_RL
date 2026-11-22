import os
import sys
import copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import evaluacion_politica
from agentes.td0 import AgenteTD0

def main():
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    gamma = float(cfg.hiperparametros.gamma)
    
    # Entorno estandar (limite_pasos = 50)
    env_50 = CallesAvenidasEnv(config=cfg)
    agente_ref = AgenteTD0(env_50, politica_fija="codiciosa_simple", gamma=gamma)
    pol_codiciosa = agente_ref.obtener_politica()
    V_pi_50 = evaluacion_politica(env_50, pol_codiciosa, gamma=gamma)
    
    # Entorno sin truncamiento (limite_pasos = 5000)
    cfg_5000 = copy.deepcopy(cfg)
    cfg_5000.limite_pasos = 5000
    env_5000 = CallesAvenidasEnv(config=cfg_5000)
    V_pi_5000 = evaluacion_politica(env_5000, pol_codiciosa, gamma=gamma)
    
    # 1. Entrenar TD(0) con alpha constante
    agente_const = AgenteTD0(env_50, politica_fija="codiciosa_simple", gamma=gamma, alpha=0.1, alpha_schedule="constante")
    agente_const.entrenar(num_episodios=3000, semilla_partida_base=0)
    
    # 2. Entrenar TD(0) con alpha 1/N
    agente_inv_n = AgenteTD0(env_50, politica_fija="codiciosa_simple", gamma=gamma, alpha_schedule="1/N")
    agente_inv_n.entrenar(num_episodios=3000, semilla_partida_base=0)
    
    # Mascara de estados visitados >= 50
    N_s = agente_const.N_s
    mask_50 = N_s >= 50
    num_estados_ge50 = int(np.sum(mask_50))
    
    rmse_const_ge50 = float(np.sqrt(np.mean((agente_const.V[mask_50] - V_pi_50[mask_50]) ** 2)))
    rmse_invn_ge50 = float(np.sqrt(np.mean((agente_inv_n.V[mask_50] - V_pi_50[mask_50]) ** 2)))
    
    diff_dp_50_vs_5000_max = float(np.max(np.abs(V_pi_50 - V_pi_5000)))
    
    print("--- COMPARATIVA ALFA Y TRUNCAMIENTO ---")
    print(f"gamma: {gamma}")
    print(f"num_estados_visitados_ge50: {num_estados_ge50}")
    print(f"rmse_constante_ge50: {rmse_const_ge50:.6f}")
    print(f"rmse_1_sobre_N_ge50: {rmse_invn_ge50:.6f}")
    print(f"max_diff_Vpi_limite50_vs_5000: {diff_dp_50_vs_5000_max:.8f}")
    
    # 10 estados mas visitados
    top10_indices = np.argsort(N_s)[::-1][:10]
    
    print("--- TABLA 10 ESTADOS MAS VISITADOS ---")
    print("estado_idx,raton,gato,mapa,cd,N_s,V_pi_DP,V_TD0_const,V_TD0_1_over_N")
    for s_idx in top10_indices:
        est = env_50.decodificar_estado(int(s_idx))
        r_pos = (int(est.pos_raton[0]), int(est.pos_raton[1]))
        g_pos = (int(est.pos_gato[0]), int(est.pos_gato[1]))
        m = int(est.mapa)
        cd = int(est.cooldown_restante)
        n = int(N_s[s_idx])
        v_dp = float(V_pi_50[s_idx])
        v_c = float(agente_const.V[s_idx])
        v_inv = float(agente_inv_n.V[s_idx])
        print(f"{int(s_idx)},{r_pos},{g_pos},{m},{cd},{n},{v_dp:.4f},{v_c:.4f},{v_inv:.4f}")

if __name__ == "__main__":
    main()

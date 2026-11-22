import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp

def analizar_movimientos_gato(perfil=None, num_partidas=10_000, semilla_base=2000):
    cfg = cargar_config("reglas.yaml", perfil=perfil)
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    pol_opt = ref["politica"]
    p_rand = float(cfg.gato.prob_movimiento_aleatorio)
    
    rng = np.random.default_rng(semilla_base)
    
    total_pasos_gato = 0
    mov_no_bfs = 0
    mov_bfs = 0
    suma_esperanza_analitica_no_bfs = 0.0
    
    for i in range(num_partidas):
        s_ep = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=s_ep)
        term, trunc = False, False
        
        while not (term or trunc):
            s_idx = env.codificar_estado(obs)
            a = int(pol_opt[s_idx])
            
            # Guardar estado previo antes del paso
            rg_prev, cg_prev = obs.pos_gato
            rm_prev, cm_prev = obs.pos_raton
            mapa_prev = obs.mapa
            
            # Si el raton se mueve primero: la nueva posicion del raton determina el objetivo del gato
            if a == env.ACCION_GIRAR and obs.cooldown_restante == 0:
                rm_post, cm_post = rm_prev, cm_prev
                mapa_post = 1 - mapa_prev
            elif a in env.deltas_accion:
                dr, dc = env.deltas_accion[a]
                nr, nc = rm_prev + dr, cm_prev + dc
                if env.es_celda_valida(nr, nc) and not env.hay_pared((rm_prev, cm_prev), (nr, nc), mapa_prev):
                    rm_post, cm_post = nr, nc
                else:
                    rm_post, cm_post = rm_prev, cm_prev
                mapa_post = mapa_prev
            else:
                rm_post, cm_post = rm_prev, cm_prev
                mapa_post = mapa_prev
                
            # Pasos BFS optimos del gato hacia (rm_post, cm_post) en mapa_post
            vecinos_gato = env.obtener_vecinos_legales((rg_prev, cg_prev), mapa_post)
            mejores_bfs = env._calcular_pasos_bfs_gato((rg_prev, cg_prev), (rm_post, cm_post), mapa_post)
            
            obs, r, term, trunc, _ = env.step(a)
            
            # Si el raton llego a la salida inmediatamente y no hubo turno del gato
            if (rm_post, cm_post) == env.salida:
                pass
            else:
                rg_post, cg_post = obs.pos_gato
                total_pasos_gato += 1
                
                # Esperanza analitica en este paso
                num_v = len(vecinos_gato)
                num_b = len(mejores_bfs)
                p_no_bfs_paso = (p_rand * (num_v - num_b) / num_v) if num_v > 0 else 0.0
                suma_esperanza_analitica_no_bfs += p_no_bfs_paso
                
                if (rg_post, cg_post) in mejores_bfs:
                    mov_bfs += 1
                else:
                    mov_no_bfs += 1

    frac_no_bfs = mov_no_bfs / total_pasos_gato if total_pasos_gato > 0 else 0.0
    esp_analitica_frac = suma_esperanza_analitica_no_bfs / total_pasos_gato if total_pasos_gato > 0 else 0.0
    
    return {
        "perfil": perfil if perfil else "7x7_default",
        "num_partidas": num_partidas,
        "prob_aleatoria_config": p_rand,
        "total_pasos_gato": total_pasos_gato,
        "mov_bfs": mov_bfs,
        "mov_no_bfs": mov_no_bfs,
        "frac_no_bfs": frac_no_bfs,
        "frac_esperada_analitica_no_bfs": esp_analitica_frac,
        "promedio_pasos_gato_por_partida": total_pasos_gato / num_partidas,
    }

def main():
    res_5x5 = analizar_movimientos_gato(perfil="prototipo_5x5", num_partidas=10_000, semilla_base=2000)
    res_7x7 = analizar_movimientos_gato(perfil=None, num_partidas=10_000, semilla_base=2000)
    
    print("perfil,partidas,p_rand_cfg,total_pasos,mov_bfs,mov_no_bfs,frac_no_bfs,esp_analitica_no_bfs,pasos_gato_medio")
    for r in [res_5x5, res_7x7]:
        print(f"{r['perfil']},{r['num_partidas']},{r['prob_aleatoria_config']:.2f},{r['total_pasos_gato']},{r['mov_bfs']},{r['mov_no_bfs']},{r['frac_no_bfs']:.6f},{r['frac_esperada_analitica_no_bfs']:.6f},{r['promedio_pasos_gato_por_partida']:.2f}")

if __name__ == "__main__":
    main()

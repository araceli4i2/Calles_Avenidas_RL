import os
import sys
import copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv

def simular_politica_aleatoria(p_gato_aleatorio, num_partidas=10_000, semilla_base=3000):
    cfg = cargar_config("reglas.yaml", perfil=None)
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.gato.prob_movimiento_aleatorio = p_gato_aleatorio
    env = CallesAvenidasEnv(config=cfg_copy)
    
    rng = np.random.default_rng(semilla_base)
    salidas = 0
    capturas = 0
    tiempos = 0
    
    for i in range(num_partidas):
        s_ep = int(rng.integers(0, 1_000_000_000))
        obs, _ = env.reset(seed=s_ep)
        term, trunc = False, False
        while not (term or trunc):
            val_acc = env.acciones_validas(obs)
            a = int(rng.choice(val_acc))
            obs, r, term, trunc, info = env.step(a)
            
        tipo = info.get("tipo_de_fin", "")
        if tipo == "salida":
            salidas += 1
        elif tipo == "captura":
            capturas += 1
        else:
            tiempos += 1
            
    p_salida = salidas / num_partidas
    p_captura = capturas / num_partidas
    p_tiempo = tiempos / num_partidas
    se_salida = np.sqrt(p_salida * (1.0 - p_salida) / num_partidas)
    ic_inf = p_salida - 1.96 * se_salida
    ic_sup = p_salida + 1.96 * se_salida
    
    return {
        "p_gato_aleatorio": p_gato_aleatorio,
        "partidas": num_partidas,
        "salidas": salidas,
        "capturas": capturas,
        "tiempos": tiempos,
        "tasa_salida_pct": p_salida * 100.0,
        "tasa_captura_pct": p_captura * 100.0,
        "tasa_tiempo_pct": p_tiempo * 100.0,
        "ic95_salida_inf_pct": ic_inf * 100.0,
        "ic95_salida_sup_pct": ic_sup * 100.0,
    }

def main():
    res_55 = simular_politica_aleatoria(0.55, num_partidas=10_000, semilla_base=3000)
    res_58 = simular_politica_aleatoria(0.58, num_partidas=10_000, semilla_base=3000)
    
    print("p_gato_aleatorio,partidas,salidas,capturas,tiempos,tasa_salida_pct,ic95_inf_pct,ic95_sup_pct,tasa_captura_pct,tasa_tiempo_pct")
    for r in [res_55, res_58]:
        print(f"{r['p_gato_aleatorio']:.2f},{r['partidas']},{r['salidas']},{r['capturas']},{r['tiempos']},{r['tasa_salida_pct']:.2f},{r['ic95_salida_inf_pct']:.2f},{r['ic95_salida_sup_pct']:.2f},{r['tasa_captura_pct']:.2f},{r['tasa_tiempo_pct']:.2f}")

if __name__ == "__main__":
    main()

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import scipy.stats as stats
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp, iteracion_valor

def verificar_5x5():
    print("=" * 80)
    print("VERIFICACIÓN 1: PROTOTIPO 5X5 - VARIANZA DEL RETORNO DESCONTADO (10.000 PARTIDAS)")
    print("=" * 80)
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)
    
    N = env.config.tablero.tamano
    print(f"Perfil: prototipo_5x5")
    print(f"Dimensiones: {N}x{N}")
    print(f"gato.prob_movimiento_aleatorio: {cfg.gato.prob_movimiento_aleatorio}")
    print(f"gato.mueve_cada: {cfg.gato.mueve_cada}")
    
    ref = cargar_referencia_dp(env)
    if ref is None:
        V_opt, Q_opt, pol_opt, _ = iteracion_valor(env)
    else:
        V_opt, pol_opt = ref["V"], ref["politica"]
        
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_s0 = float(V_opt[s0_idx])
    gamma = float(cfg.hiperparametros.gamma)
    
    retornos = []
    num_partidas = 10_000
    for i in range(num_partidas):
        obs, _ = env.reset(seed=100_000 + i)
        term, trunc = False, False
        g = 0.0
        descuento = 1.0
        while not (term or trunc):
            s_idx = env.codificar_estado(obs)
            a = int(pol_opt[s_idx])
            obs, r, term, trunc, _ = env.step(a)
            g += descuento * r
            descuento *= gamma
        retornos.append(g)
        
    retornos = np.array(retornos)
    media = float(np.mean(retornos))
    varianza = float(np.var(retornos, ddof=1))
    std = float(np.std(retornos, ddof=1))
    se = std / np.sqrt(num_partidas)
    ci_95 = (media - 1.96 * se, media + 1.96 * se)
    
    print(f"V*(s0) analítico DP: {v_s0:.6f}")
    print(f"Retorno descontado medio (10.000 partidas): {media:.6f}")
    print(f"Varianza muestral del retorno: {varianza:.6e}")
    print(f"Desviación estándar: {std:.6e}")
    print(f"Error estándar (SE): {se:.6e}")
    print(f"Intervalo de confianza 95%: [{ci_95[0]:.6f}, {ci_95[1]:.6f}]")
    print(f"Ancho del IC 95%: {ci_95[1] - ci_95[0]:.6e}")

def verificar_7x7():
    print("\n" + "=" * 80)
    print("VERIFICACIÓN 1 (CONT.): ENTORNO OFICIAL 7X7 ESTOCÁSTICO (10.000 PARTIDAS)")
    print("=" * 80)
    cfg = cargar_config("reglas.yaml", perfil=None)
    env = CallesAvenidasEnv(config=cfg)
    
    N = env.config.tablero.tamano
    print(f"Perfil: oficial 7x7")
    print(f"Dimensiones: {N}x{N}")
    print(f"gato.prob_movimiento_aleatorio: {cfg.gato.prob_movimiento_aleatorio}")
    print(f"gato.mueve_cada: {cfg.gato.mueve_cada}")
    
    ref = cargar_referencia_dp(env)
    if ref is None:
        V_opt, Q_opt, pol_opt, _ = iteracion_valor(env)
    else:
        V_opt, pol_opt = ref["V"], ref["politica"]
        
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_s0 = float(V_opt[s0_idx])
    gamma = float(cfg.hiperparametros.gamma)
    
    retornos = []
    num_partidas = 10_000
    for i in range(num_partidas):
        obs, _ = env.reset(seed=200_000 + i)
        term, trunc = False, False
        g = 0.0
        descuento = 1.0
        while not (term or trunc):
            s_idx = env.codificar_estado(obs)
            a = int(pol_opt[s_idx])
            obs, r, term, trunc, _ = env.step(a)
            g += descuento * r
            descuento *= gamma
        retornos.append(g)
        
    retornos = np.array(retornos)
    media = float(np.mean(retornos))
    varianza = float(np.var(retornos, ddof=1))
    std = float(np.std(retornos, ddof=1))
    se = std / np.sqrt(num_partidas)
    ci_95 = (media - 1.96 * se, media + 1.96 * se)
    contiene = ci_95[0] <= v_s0 <= ci_95[1]
    
    print(f"V*(s0) analítico DP: {v_s0:.6f}")
    print(f"Retorno descontado medio (10.000 partidas): {media:.6f}")
    print(f"Varianza muestral del retorno: {varianza:.6f}")
    print(f"Desviación estándar: {std:.6f}")
    print(f"Error estándar (SE): {se:.6f}")
    print(f"Intervalo de confianza 95%: [{ci_95[0]:.6f}, {ci_95[1]:.6f}]")
    print(f"Ancho del IC 95%: {ci_95[1] - ci_95[0]:.6f}")
    print(f"¿V*(s0) cae dentro del IC 95%?: {contiene}")

if __name__ == "__main__":
    verificar_5x5()
    verificar_7x7()

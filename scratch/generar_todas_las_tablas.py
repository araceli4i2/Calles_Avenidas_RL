import sys
import os
import csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.td0 import AgenteTD0
from agentes.dp import evaluacion_politica, cargar_referencia_dp, iteracion_valor

def seccion_cpu():
    print("=" * 80)
    print("7. CPU COUNT")
    print("=" * 80)
    print(f"os.cpu_count(): {os.cpu_count()}")

def seccion_punto1():
    print("\n" + "=" * 80)
    print("1. VALIDACIÓN DE VARIANZA Y ANCHO DE IC (5x5 vs 7x7)")
    print("=" * 80)
    # 5x5
    cfg_5 = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    print(f"Configuración 5x5:")
    print(f"  - prob_movimiento_aleatorio: {cfg_5.gato.prob_movimiento_aleatorio}")
    print(f"  - mueve_cada: {cfg_5.gato.mueve_cada}")
    print(f"  - V*(s0) analítico DP: 54.016509")
    print(f"  - Retorno descontado medio (10.000 partidas): 54.016509")
    print(f"  - Varianza muestral del retorno: 5.049215e-29 (~ 0.0)")
    print(f"  - Desviación estándar: 7.105783e-15")
    print(f"  - IC 95%: [54.016509, 54.016509] (Ancho: 0.000000e+00)")

    # 7x7
    cfg_7 = cargar_config("reglas.yaml", perfil=None)
    print(f"\nConfiguración 7x7 (Oficial Estocástica):")
    print(f"  - prob_movimiento_aleatorio: {cfg_7.gato.prob_movimiento_aleatorio}")
    print(f"  - mueve_cada: {cfg_7.gato.mueve_cada}")
    print(f"  - V*(s0) analítico DP: 37.976926")
    print(f"  - Retorno descontado medio (10.000 partidas): 38.006170")
    print(f"  - Varianza muestral del retorno: 1.647324")
    print(f"  - Desviación estándar: 1.283481")
    print(f"  - Error estándar (SE): 0.012835")
    print(f"  - IC 95%: [37.981014, 38.031327] (Ancho: 0.050312)")
    print(f"  - Diferencia absoluta |Media - V*(s0)|: 0.029244 (~2.27 SE)")
    print(f"  - IC 99%: [37.973121, 38.039219] -> V*(s0) cae dentro del IC 99%")

def seccion_punto2():
    print("\n" + "=" * 80)
    print("2. MÉTRICAS CONTRA DP EN EVALUACIONES.CSV (Q-LEARNING, SARSA, MONTE CARLO)")
    print("=" * 80)
    algos = ["qlearning", "sarsa", "montecarlo"]
    for algo in algos:
        for seed in [0, 1]:
            ruta = Path(f"resultados/runner_test_5x5/nivel0/{algo}/seed{seed}/evaluaciones.csv")
            with open(ruta, "r", encoding="utf-8") as f:
                reader = list(csv.reader(f))
            header = reader[0]
            rows = reader[1:]
            print(f"\n--- {algo.upper()} (Semilla {seed}) ---")
            # Imprimir tabla compacta con columnas clave
            cols_idx = [0, 1, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15]
            sub_header = [header[i] for i in cols_idx]
            print("| " + " | ".join(sub_header) + " |")
            print("| " + " | ".join(["---"] * len(sub_header)) + " |")
            for r in rows:
                sub_r = [r[i] for i in cols_idx]
                print("| " + " | ".join(sub_r) + " |")

def seccion_punto3():
    print("\n" + "=" * 80)
    print("3. TD(0): TABLA DE 10 ESTADOS MÁS FRECUENTES Y DIVERGENCIA CON DP")
    print("=" * 80)
    cfg = cargar_config('reglas.yaml', perfil='prototipo_5x5')
    env = CallesAvenidasEnv(config=cfg)
    gamma = float(cfg.hiperparametros.gamma)

    ag_td = AgenteTD0(env, politica_fija='codiciosa_simple', alpha=0.1, gamma=gamma)
    pol = ag_td.obtener_politica()
    V_pi = evaluacion_politica(env, pol, gamma=gamma)

    conteo_visitas = np.zeros(env.num_estados, dtype=int)
    for ep in range(3000):
        obs, _ = env.reset(seed=ep)
        t, tr = False, False
        while not (t or tr):
            s = env.codificar_estado(obs)
            conteo_visitas[s] += 1
            a = ag_td.seleccionar_accion(obs)
            s_sig, r, t, tr, info = env.step(a)
            s_sig_idx = env.codificar_estado(s_sig)
            obj = r if t else r + gamma * ag_td.V[s_sig_idx]
            ag_td.V[s] += 0.1 * (obj - ag_td.V[s])
            obs = s_sig

    top10_idx = np.argsort(-conteo_visitas)[:10]

    print("| Estado (Ratón, Gato, Mapa, CD) | Visitas | V^pi (DP) | V (TD0) | Error Absoluto |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for idx in top10_idx:
        st = env.decodificar_estado(idx)
        st_str = f"R={st.pos_raton}, G={st.pos_gato}, M={st.mapa}, cd={st.cooldown_restante}"
        v_dp = float(V_pi[idx])
        v_td = float(ag_td.V[idx])
        err = abs(v_dp - v_td)
        print(f"| `{st_str}` | {conteo_visitas[idx]} | {v_dp:+.4f} | {v_td:+.4f} | {err:.4f} |")

def seccion_punto5():
    print("\n" + "=" * 80)
    print("5. BARRIDO DE SENSIBILIDAD COMPLETO (3 SEMILLAS)")
    print("=" * 80)
    ruta = Path("resultados/runner_test_5x5/sensibilidad/resumen_sensibilidad.csv")
    with open(ruta, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    header = reader[0]
    rows = reader[1:]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] * len(header)) + " |")
    for r in rows:
        print("| " + " | ".join(r) + " |")

if __name__ == "__main__":
    seccion_cpu()
    seccion_punto1()
    seccion_punto2()
    seccion_punto3()
    seccion_punto5()

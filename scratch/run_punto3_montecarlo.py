import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones

def main():
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    V_ref = ref["V"]
    pol_ref = ref["politica"]
    
    semillas = [0, 1]
    num_episodios = 3000
    evaluar_cada = 100
    partidas_eval = 100
    
    # Re-entrenar solo montecarlo para guardar N_sa en checkpoint
    for sem in semillas:
        ejecutar_entrenamiento_con_evaluaciones(
            env=env,
            nombre_algo="montecarlo",
            nivel="nivel0",
            semilla=sem,
            num_episodios=num_episodios,
            evaluar_cada=evaluar_cada,
            partidas_evaluacion=partidas_eval,
            ruta_base="resultados",
            V_ref=V_ref,
            pol_ref=pol_ref,
            forzar=True,
        )
            
    print("--- ESTADO 311 MONTE CARLO ---")
    print("semilla,accion_idx,accion_nombre,N_sa,Q_sa")
    nombres_acciones = {0: "arriba", 1: "abajo", 2: "izquierda", 3: "derecha", 4: "girar"}
    
    for sem in semillas:
        dir_exp = Path("resultados") / "nivel0" / "montecarlo" / f"seed{sem}"
        chk = np.load(dir_exp / "checkpoint.npz")
        Q = chk["Q"]
        N_sa = chk["N_sa"] if "N_sa" in chk else np.zeros_like(Q)
        val_acc = env.acciones_validas(311)
        for a in val_acc:
            print(f"{sem},{int(a)},{nombres_acciones.get(int(a), str(a))},{int(N_sa[311, a])},{float(Q[311, a]):.6f}")

    print("--- EVALUACIONES FINALES EP 3000 (INCLUYENDO ACCIONES SUICIDAS) ---")
    print("algoritmo,semilla,tasa_salida,tasa_captura,tasa_tiempo,recompensa_media,diff_v_s0,subopt_v_s0,v_pi_eps_s0,acciones_suicidas_pct")
    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    for algo in algoritmos:
        for sem in semillas:
            ruta_csv = Path("resultados") / "nivel0" / algo / f"seed{sem}" / "evaluaciones.csv"
            with open(ruta_csv, "r", encoding="utf-8") as f:
                lineas = [l.strip().split(",") for l in f if l.strip()]
            header = lineas[0]
            ultima = lineas[-1]
            d = dict(zip(header, ultima))
            print(f"{algo},{sem},{d.get('tasa_salida','')},{d.get('tasa_captura','')},{d.get('tasa_tiempo','')},{d.get('recompensa_media','')},{d.get('diff_v_s0','')},{d.get('subopt_v_s0','')},{d.get('v_pi_eps_s0','')},{d.get('acciones_suicidas_pct','')}")

if __name__ == "__main__":
    main()

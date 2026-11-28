import sys
from pathlib import Path

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np
from dashboard.jugar import CallesAvenidasEnv

env = CallesAvenidasEnv(perfil="nivel0")
N_s = env.num_estados

# Cargar pi* oficial de Nivel 0
ruta_ref = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")
pi_opt = np.load(ruta_ref / "politica.npy")

# Precomputar acciones válidas
validas_por_estado = [env.acciones_validas(s) for s in range(N_s)]

ruta_base = Path("resultados/nivel0")

print(f"{'Algoritmo':<12} | {'Métrica':<15} | {'Sin Máscara (Fig. 7)':<22} | {'Con pi_mask':<15} | {'Diferencia':<10}")
print("-" * 80)

resultados_tabla = {}

for algo in ["qlearning", "sarsa", "montecarlo"]:
    conc_glob_raw = []
    conc_vis_raw = []
    conc_pond_raw = []

    conc_glob_mask = []
    conc_vis_mask = []
    conc_pond_mask = []

    for s in range(10):
        snap_p = ruta_base / algo / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz"
        vis_p = ruta_base / algo / f"seed{s}" / "visitas.npy"

        snap = np.load(snap_p)
        vis = np.load(vis_p)
        Q = snap["Q"]
        pi_raw = snap["politica"]

        # Calcular pi_mask
        pi_m = np.zeros(N_s, dtype=np.int32)
        for s_idx in range(N_s):
            val = validas_por_estado[s_idx]
            if val:
                sub_q = Q[s_idx, val]
                max_q = np.max(sub_q)
                cands = [val[i] for i in np.flatnonzero(sub_q == max_q)]
                pi_m[s_idx] = cands[0]

        mask_vis = vis > 0
        w = vis[mask_vis].astype(float)
        w_sum = np.sum(w)

        # Raw (sin máscara)
        conc_glob_raw.append(float(np.mean(pi_raw == pi_opt) * 100.0))
        conc_vis_raw.append(float(np.mean(pi_raw[mask_vis] == pi_opt[mask_vis]) * 100.0))
        conc_pond_raw.append(float(np.sum((pi_raw[mask_vis] == pi_opt[mask_vis]) * w) / w_sum * 100.0))

        # Con pi_mask
        conc_glob_mask.append(float(np.mean(pi_m == pi_opt) * 100.0))
        conc_vis_mask.append(float(np.mean(pi_m[mask_vis] == pi_opt[mask_vis]) * 100.0))
        conc_pond_mask.append(float(np.sum((pi_m[mask_vis] == pi_opt[mask_vis]) * w) / w_sum * 100.0))

    m_glob_raw = np.mean(conc_glob_raw)
    m_glob_mask = np.mean(conc_glob_mask)
    m_vis_raw = np.mean(conc_vis_raw)
    m_vis_mask = np.mean(conc_vis_mask)
    m_pond_raw = np.mean(conc_pond_raw)
    m_pond_mask = np.mean(conc_pond_mask)

    print(f"{algo:<12} | {'Global':<15} | {m_glob_raw:6.2f} %               | {m_glob_mask:6.2f} %        | {m_glob_mask - m_glob_raw:+6.2f} %")
    print(f"{algo:<12} | {'En visitados':<15} | {m_vis_raw:6.2f} %               | {m_vis_mask:6.2f} %        | {m_vis_mask - m_vis_raw:+6.2f} %")
    print(f"{algo:<12} | {'Ponderada':<15} | {m_pond_raw:6.2f} %               | {m_pond_mask:6.2f} %        | {m_pond_mask - m_pond_raw:+6.2f} %")
    print("-" * 80)

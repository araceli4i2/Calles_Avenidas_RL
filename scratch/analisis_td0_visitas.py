from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.td0 import AgenteTD0
from agentes.dp import evaluacion_politica
import numpy as np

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

print("| Estado (Raton, Gato, Mapa, CD) | Visitas | V^pi (DP) | V (TD0) | Error Absoluto |")
print("| :--- | :---: | :---: | :---: | :---: |")
for idx in top10_idx:
    st = env.decodificar_estado(idx)
    st_str = f"R={st.pos_raton}, G={st.pos_gato}, M={st.mapa}, cd={st.cooldown_restante}"
    v_dp = float(V_pi[idx])
    v_td = float(ag_td.V[idx])
    err = abs(v_dp - v_td)
    print(f"| `{st_str}` | {conteo_visitas[idx]} | {v_dp:+.4f} | {v_td:+.4f} | {err:.4f} |")

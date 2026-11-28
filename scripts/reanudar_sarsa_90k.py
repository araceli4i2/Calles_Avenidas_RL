"""
Experimento de extensión para el análisis de estancamiento (SARSA Nivel 1):
Reanuda 2 semillas con 'patrón observado' de giro (seed0 y seed3) durante 30.000 episodios
adicionales (de ep 60.001 a 90.000, con epsilon=0.05) para verificar empíricamente
si el algoritmo escapa del modo de giro o permanece anclado en él.
"""

import time
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.sarsa import AgenteSARSA
from agentes.dp import evaluacion_politica


def cargar_matrices_sparse(ref_dir: Path):
    """Carga instantáneamente las matrices sparse precalculadas de Nivel 1."""
    p_npz = ref_dir / "transiciones_sparse.npz"
    data = np.load(p_npz, allow_pickle=True)
    ms_c = []
    rec_c = []
    for a in range(9):
        P_a = sp.csr_matrix(
            (data[f"data_{a}"], data[f"indices_{a}"], data[f"indptr_{a}"]),
            shape=data[f"shape_{a}"]
        )
        ms_c.append(P_a)
        rec_c.append(data[f"r_{a}"])
    return ms_c, rec_c


def reanudar_semilla(semilla: int, eps_extra: int = 30000, ms_c=None, rec_c=None):
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)

    # Cargar referencia DP
    ref_dir = Path("resultados/referencia") / cfg.hash_sha256
    v_ref = np.load(ref_dir / "valores_v.npy")
    pol_ref = np.load(ref_dir / "politica.npy")

    if ms_c is None or rec_c is None:
        ms_c, rec_c = cargar_matrices_sparse(ref_dir)

    s0, _ = env.reset(seed=0)
    s0_idx = env.codificar_estado(s0)

    # Cargar checkpoint a 60k
    p_chk = Path(f"resultados/nivel1/sarsa/seed{semilla}/checkpoint.npz")
    data_chk = np.load(p_chk)

    agente = AgenteSARSA(env)
    agente.Q = data_chk["Q"].copy()
    agente.epsilon = float(data_chk["epsilon"])

    # Evaluación inicial a 60k
    pol_60k = agente.obtener_politica()
    val_s0 = env.acciones_validas(s0_idx)
    best_a_60k = val_s0[int(np.argmax(agente.Q[s0_idx, val_s0]))]

    v_pi_60k = evaluacion_politica(env, pol_60k, gamma=cfg.hiperparametros.gamma, matrices_sparse=ms_c, recompensas_esperadas=rec_c)
    subopt_60k = float(v_ref[s0_idx] - v_pi_60k[s0_idx])

    t0 = time.time()
    semilla_partida_base = semilla * 100_000

    # Entrenar de 60.001 a 60.000 + eps_extra
    ep_fin = 60000 + eps_extra
    print(f"\n[Semilla {semilla}] Reanudando SARSA desde ep 60.001 hasta {ep_fin} (epsilon={agente.epsilon:.4f})...", flush=True)

    # Muestreo cada 10.000 episodios
    for bloque_fin in range(70000, ep_fin + 1, 10000):
        t_b0 = time.time()
        agente.entrenar(
            num_episodios=bloque_fin,
            inicio_episodio=bloque_fin - 10000 + 1,
            total_episodios_decay=60000,
            registro=None,
            snapshots=[],
            replays=[],
            semilla_partida_base=semilla_partida_base,
            es_final=(bloque_fin >= ep_fin),
        )
        pol_b = agente.obtener_politica()
        best_a_b = val_s0[int(np.argmax(agente.Q[s0_idx, val_s0]))]
        v_pi_b = evaluacion_politica(env, pol_b, gamma=cfg.hiperparametros.gamma, matrices_sparse=ms_c, recompensas_esperadas=rec_c)
        sub_b = float(v_ref[s0_idx] - v_pi_b[s0_idx])
        t_b = time.time() - t_b0
        print(f"  -> Ep {bloque_fin} ({t_b:.1f}s): subopt(s0) = {sub_b:.4f}, a*(s0) = {best_a_b} ({env.nombres_acciones[best_a_b]}), Q(s0) = {[(env.nombres_acciones[a], round(float(agente.Q[s0_idx, a]), 2)) for a in val_s0]}", flush=True)

    t_total = time.time() - t0

    pol_final = agente.obtener_politica()
    best_a_final = val_s0[int(np.argmax(agente.Q[s0_idx, val_s0]))]
    v_pi_final = evaluacion_politica(env, pol_final, gamma=cfg.hiperparametros.gamma, matrices_sparse=ms_c, recompensas_esperadas=rec_c)
    subopt_final = float(v_ref[s0_idx] - v_pi_final[s0_idx])

    # Simular 1000 partidas greedy para medir desempeño en juego
    salidas = 0
    capturas = 0
    pasos_list = []
    giros_list = []
    tuneles_list = []

    for s_eval in range(1000):
        obs, _ = env.reset(seed=s_eval)
        t = 1
        term, trunc = False, False
        usado_t = False
        usado_g = False
        while not (term or trunc):
            s_c = env.codificar_estado(obs)
            a = int(pol_final[s_c])
            obs, r, term, trunc, info = env.step(a)
            if not usado_t and info.get("habilidad_usada") == "tunel":
                tuneles_list.append(t)
                usado_t = True
            if not usado_g and info.get("giro_usado", False):
                giros_list.append(t)
                usado_g = True
            t += 1
        if term and r > 0:
            salidas += 1
        elif term and r <= -100:
            capturas += 1
        pasos_list.append(t - 1)

    return {
        "semilla": semilla,
        "tiempo_seg": t_total,
        "subopt_60k": subopt_60k,
        "best_a_60k": env.nombres_acciones[best_a_60k],
        "subopt_90k": subopt_final,
        "best_a_90k": env.nombres_acciones[best_a_final],
        "delta_subopt": subopt_final - subopt_60k,
        "tasa_salida_90k": salidas / 10.0,
        "tasa_captura_90k": capturas / 10.0,
        "pasos_medios_90k": np.mean(pasos_list),
        "fraccion_tunel": len(tuneles_list) / 1000.0,
        "fraccion_giro": len(giros_list) / 1000.0,
    }


def main():
    print("=" * 105, flush=True)
    print("EXPERIMENTO DE EXTENSIÓN: REANUDACIÓN DE 2 SEMILLAS CON 'PATRÓN OBSERVADO' A 90.000 EPISODIOS", flush=True)
    print("Objetivo: Comprobar empíricamente si 30.000 episodios adicionales permiten escapar del modo de giro en s0.", flush=True)
    print("=" * 105, flush=True)

    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    ref_dir = Path("resultados/referencia") / cfg.hash_sha256
    ms_c, rec_c = cargar_matrices_sparse(ref_dir)

    resultados = []
    for s in [0, 3]:
        res = reanudar_semilla(s, eps_extra=30000, ms_c=ms_c, rec_c=rec_c)
        resultados.append(res)

    print("\n" + "=" * 105, flush=True)
    print("RESULTADOS COMPARATIVOS 60K vs 90K PARA LAS SEMILLAS REANUDADAS", flush=True)
    print("=" * 105, flush=True)
    header = f"{'Semilla':<8} | {'subopt (60k)':<14} | {'subopt (90k)':<14} | {'Delta subopt':<14} | {'a*(s0) 60k':<12} | {'a*(s0) 90k':<12} | {'Salida 90k':<12} | {'Tiempo':<8} | {'¿Sale del modo?'}"
    print(header, flush=True)
    print("-" * 105, flush=True)

    for r in resultados:
        sale = "SÍ" if r["subopt_90k"] < 2.0 else "NO (Permanece en modo)"
        str_delta = f"{r['delta_subopt']:+.4f}"
        print(f"seed{r['semilla']:<4} | {r['subopt_60k']:<14.4f} | {r['subopt_90k']:<14.4f} | {str_delta:<14} | {r['best_a_60k']:<12} | {r['best_a_90k']:<12} | {r['tasa_salida_90k']:<12.1f}% | {r['tiempo_seg']:<6.1f}s | {sale}", flush=True)

    print("=" * 105, flush=True)


if __name__ == "__main__":
    main()

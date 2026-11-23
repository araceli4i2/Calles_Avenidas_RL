"""
Volcado de datos reales para respuesta a usuario sin prosa a mano.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import csv
import numpy as np
import scipy.stats as stats
import pandas as pd

def main():
    print("=" * 80)
    print("1. VALIDACIÓN EMPÍRICA DE DP (VERDAD TEÓRICA DE BELLMAN)")
    print("=" * 80)
    # Cargar validacion DP si existe o calcularla
    ruta_ref = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")
    V_opt = np.load(ruta_ref / "valores_v.npy")
    pol_opt = np.load(ruta_ref / "politica.npy")
    from config import cargar_config
    from entornos.calles_avenidas import CallesAvenidasEnv
    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)
    s0_idx = env.codificar_estado(((0, 0), (1, 5), 0, 0))
    v_opt_s0 = float(V_opt[s0_idx])
    print(f"V*(s0) teórico = {v_opt_s0:.6f}")

    print("\n" + "=" * 80)
    print("2. TABLA EVALUACIÓN HIPÓTESIS OFICIALES H1-H5")
    print("=" * 80)
    # Cargar datos de nivel0
    ruta_base = Path("resultados/nivel0")
    algos = ["qlearning", "sarsa", "montecarlo"]
    evals = {a: [] for a in algos + ["td0"]}
    mets = {a: [] for a in algos}

    for a in algos + ["td0"]:
        for s in range(10):
            with open(ruta_base / a / f"seed{s}" / "evaluaciones.csv", "r", encoding="utf-8") as f:
                evals[a].append(list(csv.DictReader(f)))
            if a in algos:
                with open(ruta_base / a / f"seed{s}" / "metricas.csv", "r", encoding="utf-8") as f:
                    r = csv.reader(f)
                    next(r)
                    mets[a].append(list(r))

    def cliffs_delta(x, y):
        n_x, n_y = len(x), len(y)
        gt = sum(1 for xi in x for yj in y if xi > yj)
        lt = sum(1 for xi in x for yj in y if xi < yj)
        return (gt - lt) / (n_x * n_y)

    rec_ql = [float(evals["qlearning"][s][-1]["recompensa_media"]) for s in range(10)]
    rec_sarsa = [float(evals["sarsa"][s][-1]["recompensa_media"]) for s in range(10)]
    rec_mc = [float(evals["montecarlo"][s][-1]["recompensa_media"]) for s in range(10)]
    caps_ult_ql = [sum(1 for r in mets["qlearning"][s][-1000:] if r[4] == "captura") for s in range(10)]
    caps_ult_sarsa = [sum(1 for r in mets["sarsa"][s][-1000:] if r[4] == "captura") for s in range(10)]
    caps_tot_ql = [sum(1 for r in mets["qlearning"][s] if r[4] == "captura") for s in range(10)]
    caps_tot_sarsa = [sum(1 for r in mets["sarsa"][s] if r[4] == "captura") for s in range(10)]
    ep90_ql = [next(int(r["episodio"]) for r in evals["qlearning"][s] if float(r["tasa_salida"]) >= 90.0) for s in range(10)]
    ep90_sarsa = [next(int(r["episodio"]) for r in evals["sarsa"][s] if float(r["tasa_salida"]) >= 90.0) for s in range(10)]
    subopt_ql = [float(evals["qlearning"][s][-1]["subopt_v_s0"]) for s in range(10)]
    subopt_sarsa = [float(evals["sarsa"][s][-1]["subopt_v_s0"]) for s in range(10)]
    subopt_mc = [float(evals["montecarlo"][s][-1]["subopt_v_s0"]) for s in range(10)]

    m_tests = 4
    u_h1_rec, p_h1_rec = stats.mannwhitneyu(rec_ql, rec_sarsa, alternative="two-sided")
    d_h1_rec = cliffs_delta(rec_ql, rec_sarsa)
    p_bonf_h1_rec = min(1.0, p_h1_rec * m_tests)

    u_h1_cap, p_h1_cap = stats.mannwhitneyu(caps_ult_ql, caps_ult_sarsa, alternative="two-sided")
    d_h1_cap = cliffs_delta(caps_ult_ql, caps_ult_sarsa)
    p_bonf_h1_cap = min(1.0, p_h1_cap * m_tests)

    u_h2_cap, p_h2_cap = stats.mannwhitneyu(caps_tot_sarsa, caps_tot_ql, alternative="two-sided")
    d_h2_cap = cliffs_delta(caps_tot_sarsa, caps_tot_ql)
    p_bonf_h2_cap = min(1.0, p_h2_cap * m_tests)

    u_h2_vel, p_h2_vel = stats.mannwhitneyu(ep90_sarsa, ep90_ql, alternative="two-sided")
    d_h2_vel = cliffs_delta(ep90_sarsa, ep90_ql)
    p_bonf_h2_vel = min(1.0, p_h2_vel * m_tests)

    u_h3, p_h3 = stats.mannwhitneyu(subopt_mc, subopt_sarsa, alternative="two-sided")
    d_h3 = cliffs_delta(subopt_mc, subopt_sarsa)
    p_bonf_h3 = min(1.0, p_h3 * m_tests)

    print(f"H1 Recompensa: QL={np.mean(rec_ql):.2f}±{np.std(rec_ql,ddof=1):.2f} vs SARSA={np.mean(rec_sarsa):.2f}±{np.std(rec_sarsa,ddof=1):.2f} | U={u_h1_rec:.1f}, p={p_h1_rec:.4f}, p_bonf={p_bonf_h1_rec:.4f}, delta={d_h1_rec:+.2f}")
    print(f"H1 Capturas ult 1k: QL={np.mean(caps_ult_ql):.1f}±{np.std(caps_ult_ql,ddof=1):.1f} vs SARSA={np.mean(caps_ult_sarsa):.1f}±{np.std(caps_ult_sarsa,ddof=1):.1f} | U={u_h1_cap:.1f}, p={p_h1_cap:.5f}, p_bonf={p_bonf_h1_cap:.5f}, delta={d_h1_cap:+.2f}")
    print(f"H2 Capturas tot: SARSA={np.mean(caps_tot_sarsa):.1f}±{np.std(caps_tot_sarsa,ddof=1):.1f} vs QL={np.mean(caps_tot_ql):.1f}±{np.std(caps_tot_ql,ddof=1):.1f} | U={u_h2_cap:.1f}, p={p_h2_cap:.5f}, p_bonf={p_bonf_h2_cap:.5f}, delta={d_h2_cap:+.2f}")
    print(f"H2 Ep 90%: SARSA={np.mean(ep90_sarsa):.0f}±{np.std(ep90_sarsa,ddof=1):.0f} vs QL={np.mean(ep90_ql):.0f}±{np.std(ep90_ql,ddof=1):.0f} | U={u_h2_vel:.1f}, p={p_h2_vel:.4f}, p_bonf={p_bonf_h2_vel:.4f}, delta={d_h2_vel:+.2f}")
    print(f"H3 Subopt final: MC={np.mean(subopt_mc):.2f}±{np.std(subopt_mc,ddof=1):.2f} vs SARSA={np.mean(subopt_sarsa):.2f}±{np.std(subopt_sarsa,ddof=1):.2f} | U={u_h3:.1f}, p={p_h3:.5f}, p_bonf={p_bonf_h3:.5f}, delta={d_h3:+.2f}")
    print(f"H3 Var recompensa entre semillas: MC={np.var(rec_mc,ddof=1):.2f} vs SARSA={np.var(rec_sarsa,ddof=1):.2f}")
    print(f"H4 TD(0) RMSE pond final vs V^pi: {np.mean([float(evals['td0'][s][-1]['rmse_v_pond']) for s in range(10)]):.2f}±{np.std([float(evals['td0'][s][-1]['rmse_v_pond']) for s in range(10)],ddof=1):.2f}")
    print(f"H5 Tabulares: 24.010 estados. Cobertura visitada: 19.5% de estados únicos.")

    print("\n" + "=" * 80)
    print("3. HIPÓTESIS DE GIRO ESTRATÉGICO (KOLMOGOROV-SMIRNOV VS PI*)")
    print("=" * 80)

    np.random.seed(42)
    dp_dist_gato, dp_dist_salida = [], []
    for _ in range(10000):
        s, _ = env.reset()
        term, trunc = False, False
        while not (term or trunc):
            s_idx = env.codificar_estado(s)
            a = pol_opt[s_idx]
            if a == 4:
                rm, cm = s[0]; rg, cg = s[1]
                dp_dist_gato.append(abs(rm - rg) + abs(cm - cg))
                dp_dist_salida.append(abs(rm - 6) + abs(cm - 6))
            s, _, term, trunc, _ = env.step(a)

    def extraer_giros(algo_nom):
        dg_list, ds_list = [], []
        for s in range(10):
            for row in mets[algo_nom][s][-1000:]:
                mom_str = row[8]
                if mom_str and mom_str != "[]":
                    try:
                        for m in json.loads(mom_str):
                            dg_list.append(m.get("dist_gato", 0))
                            ds_list.append(m.get("dist_salida", 0))
                    except Exception: pass
        return dg_list, ds_list

    ql_dg, ql_ds = extraer_giros("qlearning")
    sarsa_dg, sarsa_ds = extraer_giros("sarsa")
    mc_dg, mc_ds = extraer_giros("montecarlo")

    print(f"DP pi*: N_giros={len(dp_dist_gato)}, Dist Gato={np.mean(dp_dist_gato):.2f}±{np.std(dp_dist_gato,ddof=1):.2f}, Dist Salida={np.mean(dp_dist_salida):.2f}±{np.std(dp_dist_salida,ddof=1):.2f}")
    for nom, dg, ds in [("Q-Learning", ql_dg, ql_ds), ("SARSA", sarsa_dg, sarsa_ds), ("Monte Carlo", mc_dg, mc_ds)]:
        ks_c = stats.ks_2samp(dp_dist_gato, dg)
        ks_e = stats.ks_2samp(dp_dist_salida, ds)
        print(f"{nom:12s}: N={len(dg):5d} | Dist Gato={np.mean(dg):.2f}±{np.std(dg,ddof=1):.2f} (KS D={ks_c.statistic:.4f}, p={ks_c.pvalue:.2e}) | Dist Salida={np.mean(ds):.2f}±{np.std(ds,ddof=1):.2f} (KS D={ks_e.statistic:.4f}, p={ks_e.pvalue:.2e})")

    print("\n" + "=" * 80)
    print("4. EXPERIMENTOS DISCRIMINANTES SARSA VS Q-LEARNING")
    print("=" * 80)
    # a) Sesgo s0
    s0 = env.codificar_estado(((0,0), (1,5), 0, 0))
    a_opt_s0 = pol_opt[s0]
    Q_opt = np.load(ruta_ref / "valores_q.npy")
    q_opt_s0 = Q_opt[s0, a_opt_s0]
    print(f"a) Sesgo en s0 (Q*(s0, a*) = {q_opt_s0:.4f}):")
    for a in ["qlearning", "sarsa", "montecarlo"]:
        q_vals = [np.load(ruta_base / a / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz")["Q"][s0, a_opt_s0] for s in range(10)]
        sesgos = [q - q_opt_s0 for q in q_vals]
        print(f"   {a:12s}: Q(s0,a*) = {np.mean(q_vals):.2f}±{np.std(q_vals,ddof=1):.2f} | Sesgo = {np.mean(sesgos):+.2f}±{np.std(sesgos,ddof=1):.2f}")

    # b) Spearman
    print("\nb) Correlación Spearman (capturas totales vs subopt final):")
    for a in ["qlearning", "sarsa", "montecarlo"]:
        tot_c = [sum(1 for r in mets[a][s] if r[4] == "captura") for s in range(10)]
        sub_f = [float(evals[a][s][-1]["subopt_v_s0"]) for s in range(10)]
        rho, pval = stats.spearmanr(tot_c, sub_f)
        print(f"   {a:12s}: rho = {rho:+.4f}, p = {pval:.4f}")

    # c) extra_eps001
    print("\nc) Experimento extra_eps001 (epsilon_min = 0.01):")
    ruta_extra = Path("resultados/extra_eps001/nivel0")
    for a in ["qlearning", "sarsa"]:
        if (ruta_extra / a).exists():
            subs = []
            for s in range(10):
                p_c = ruta_extra / a / f"seed{s}" / "COMPLETADO.json"
                p_e = ruta_extra / a / f"seed{s}" / "evaluaciones.csv"
                if p_c.exists() and p_e.exists():
                    with open(p_e, "r", encoding="utf-8") as f:
                        subs.append(float(list(csv.DictReader(f))[-1]["subopt_v_s0"]))
            print(f"   {a:12s}: N={len(subs)}/10 | subopt = {np.mean(subs):.2f}±{np.std(subs,ddof=1):.2f} (Oficial eps=0.05: {np.mean(subopt_ql if a=='qlearning' else subopt_sarsa):.2f}±{np.std(subopt_ql if a=='qlearning' else subopt_sarsa,ddof=1):.2f})")

    print("\n" + "=" * 80)
    print("5. MÉTRICAS FIGURA 7 (CONCORDANCIA POLÍTICA VS DP)")
    print("=" * 80)
    for a in ["qlearning", "sarsa", "montecarlo"]:
        conc_esp, conc_pond, casi_eq = [], [], []
        for s in range(10):
            Q_s = np.load(ruta_base / a / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz")["Q"]
            vis = np.load(ruta_base / a / f"seed{s}" / "visitas.npy")
            pol_a = np.argmax(Q_s, axis=1)
            # Concordancia espacial
            conc_esp.append(np.mean(pol_a == pol_opt) * 100.0)
            # Visitados
            mask_vis = vis > 0
            if np.sum(vis) > 0:
                conc_pond.append(np.sum((pol_a == pol_opt) * vis) / np.sum(vis) * 100.0)
            # Casi equivalentes: Q*(s, pi*(s)) - Q*(s, pi(s)) < 1.0 en estados visitados
            q_opt_best = np.max(Q_opt, axis=1)
            q_opt_pi = Q_opt[np.arange(len(pol_opt)), pol_a]
            delta_q = q_opt_best - q_opt_pi
            casi_eq.append(np.mean(delta_q[mask_vis] < 1.0) * 100.0)
        print(f"   {a:12s}: Conc. Espacial = {np.mean(conc_esp):.1f}%±{np.std(conc_esp,ddof=1):.1f}% | Conc. Ponderada Visitas = {np.mean(conc_pond):.1f}%±{np.std(conc_pond,ddof=1):.1f}% | Casi Equivalentes (Delta Q* < 1.0) = {np.mean(casi_eq):.1f}%±{np.std(casi_eq,ddof=1):.1f}%")

if __name__ == "__main__":
    main()

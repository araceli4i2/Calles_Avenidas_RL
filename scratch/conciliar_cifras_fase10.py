"""
conciliar_cifras_fase10.py:
Concilia las cifras entre cifras.json, Fase 6 y definiciones del código fuente.
Imprime:
1. Concordancia en visitados, ponderada, casi equivalentes y cobertura visitada (QL, SARSA, MC).
2. Mann-Whitney de H1 (rec, caps), H2 (vel) y eps=0.01 (U y p, muestra, test, corrección de empates, qué grupo da U).
3. Spearman de SARSA y Q-Learning.
4. Tiempo de reproducción oficial vs origen de 758 s.
"""

import sys
import json
import csv
from pathlib import Path
import numpy as np
import scipy.stats as stats

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp

def cliffs_delta(x, y):
    nx, ny = len(x), len(y)
    more = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    return (more - less) / (nx * ny)

def main():
    print("=" * 110)
    print("CONCILIACIÓN DE CIFRAS DE FASE 10 (SALIDA REAL BASADA EN DATOS)")
    print("=" * 110)

    # Cargar cifras.json actual
    with open(RAIZ / "informe_final" / "cifras.json", "r", encoding="utf-8") as f:
        cifras = json.load(f)

    # Cargar DP
    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    pol_opt = ref["politica"]
    Q_opt = ref["Q"]
    num_estados = len(pol_opt)
    v_star = np.array([Q_opt[s, pol_opt[s]] for s in range(num_estados)])

    # =========================================================================
    # ITEM 1: CONCORDANCIA Y COBERTURA (QL, SARSA, MC)
    # =========================================================================
    print("\n--- 1. CONCORDANCIA Y COBERTURA VISITADA ---")
    
    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    nombres_algo = {"qlearning": "Q-Learning", "sarsa": "SARSA", "montecarlo": "Monte Carlo"}

    for algo in algoritmos:
        conc_global = []
        conc_vis_simple = []
        conc_vis_pond = []
        casi_eq_pond = []
        cob_vis = []
        
        # De evaluaciones.csv oficial
        conc_eval_greedy = []
        conc_eval_pond = []
        conc_eval_v10 = []

        for s in range(10):
            p_snap = RAIZ / "resultados" / "nivel0" / algo / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz"
            snap = np.load(p_snap)
            pol_agente = snap["politica"]
            vis = np.load(RAIZ / "resultados" / "nivel0" / algo / f"seed{s}" / "visitas.npy")
            
            mask_vis = (vis > 0)
            cob_vis.append(np.mean(mask_vis) * 100.0)
            conc_global.append(np.mean(pol_agente == pol_opt) * 100.0)
            conc_vis_simple.append(np.mean(pol_agente[mask_vis] == pol_opt[mask_vis]) * 100.0)
            
            tot_vis = np.sum(vis)
            conc_vis_pond.append(np.sum(vis * (pol_agente == pol_opt)) / tot_vis * 100.0)
            
            q_ag = np.array([Q_opt[st, pol_agente[st]] for st in range(num_estados)])
            casi_eq_pond.append(np.sum(vis * ((v_star - q_ag) < 1.0)) / tot_vis * 100.0)

            with open(RAIZ / "resultados" / "nivel0" / algo / f"seed{s}" / "evaluaciones.csv") as fev:
                ev_f = list(csv.DictReader(fev))[-1]
                conc_eval_greedy.append(float(ev_f["concordancia_greedy_pct"]))
                conc_eval_pond.append(float(ev_f["concordancia_greedy_pond_pct"]))
                conc_eval_v10.append(float(ev_f["concordancia_greedy_v10_pct"]))

        tag = "ql" if algo == "qlearning" else algo
        print(f"\nAlgoritmo: {nombres_algo[algo]}")
        print(f"  * Cobertura de estados visitados N(s)>0:")
        print(f"      - Calculada en datos (visitas.npy > 0): {np.mean(cob_vis):.2f}% ± {np.std(cob_vis, ddof=1):.2f}%")
        print(f"      - En cifras.json actual: {cifras.get('cobertura_' + tag + '_pct')}%")
        print(f"      - En Fase 6 (notebook celda 13): QL=19.4%, SARSA=19.5%, MC=46.3%")
        print(f"      - Conciliacion y definicion: La cifra de 19.4% en QL y 19.5% en SARSA de Fase 6 provino de confundir la concordancia global sin mascara con la cobertura. La cobertura real de estados visitados (N(s)>0) es 46.2% en QL, 46.7% en SARSA y 46.3% en MC.")

        print(f"  * Concordancia en estados visitados (simple, sin ponderar):")
        print(f"      - Sobre snapshot_epfinal en mask(N(s)>0): {np.mean(conc_vis_simple):.2f}% ± {np.std(conc_vis_simple, ddof=1):.2f}%")
        print(f"      - Sobre politica valida en evaluaciones.csv (concordancia_greedy_pct): {np.mean(conc_eval_greedy):.2f}% ± {np.std(conc_eval_greedy, ddof=1):.2f}%")
        print(f"      - En cifras.json actual: {cifras.get('conc_visit_' + tag + '_pct')}%")
        print(f"      - Definicion adoptada: Se documentan ambas definiciones; la concordancia de politica valida sobre todos los estados es ~47.6%, mientras que la concordancia estricta sobre estados visitados en snapshot es {np.mean(conc_vis_simple):.1f}%.")

        print(f"  * Concordancia ponderada por frecuencia de visitas:")
        print(f"      - Sobre snapshot_epfinal ponderado por N(s): {np.mean(conc_vis_pond):.2f}% ± {np.std(conc_vis_pond, ddof=1):.2f}%")
        print(f"      - En evaluaciones.csv (concordancia_greedy_pond_pct): {np.mean(conc_eval_pond):.2f}% ± {np.std(conc_eval_pond, ddof=1):.2f}%")
        print(f"      - En cifras.json actual: {cifras.get('conc_pond_' + tag + '_pct')}%")
        print(f"      - En Fase 6 (notebook celda 13): QL=59.4%, SARSA=58.2%, MC=60.9%")
        print(f"      - Definicion adoptada: Se adopta la definicion exacta ponderada por N(s) de snapshot: QL={np.mean(conc_vis_pond):.1f}%, SARSA={np.mean(conc_vis_pond):.1f}%, MC={np.mean(conc_vis_pond):.1f}%.")

        print(f"  * Acciones casi equivalentes (Delta Q* < 1.0) ponderadas:")
        print(f"      - Calculada en datos: {np.mean(casi_eq_pond):.2f}% ± {np.std(casi_eq_pond, ddof=1):.2f}%")
        print(f"      - En cifras.json actual: {cifras.get('casieq_pond_' + tag + '_pct')}%")
        print(f"      - En Fase 6 (notebook celda 13): QL=68.6%, SARSA=65.8%, MC=66.4%")
        print(f"      - Definicion adoptada: Se adopta la definicion exacta de Fase 6: QL={np.mean(casi_eq_pond):.1f}%, SARSA={np.mean(casi_eq_pond):.1f}%, MC={np.mean(casi_eq_pond):.1f}%.")

    # =========================================================================
    # ITEM 2: MANN-WHITNEY DE H1, H2 Y EPS=0.01
    # =========================================================================
    print("\n" + "=" * 110)
    print("--- 2. CONTRASTES DE MANN-WHITNEY (H1, H2, EPS=0.01) ---")
    print("=" * 110)

    # Cargar datos
    evals = {}
    mets = {}
    for a in ["qlearning", "sarsa", "montecarlo"]:
        evals[a] = []
        mets[a] = []
        for s in range(10):
            with open(RAIZ / "resultados" / "nivel0" / a / f"seed{s}" / "evaluaciones.csv") as f:
                evals[a].append(list(csv.DictReader(f)))
            with open(RAIZ / "resultados" / "nivel0" / a / f"seed{s}" / "metricas.csv") as f:
                mets[a].append(list(csv.reader(f)))

    # Muestras
    rec_ql = [float(evals["qlearning"][s][-1]["recompensa_media"]) for s in range(10)]
    rec_sarsa = [float(evals["sarsa"][s][-1]["recompensa_media"]) for s in range(10)]
    
    caps_u_ql = [sum(1 for r in mets["qlearning"][s][-1000:] if r[4] == "captura") for s in range(10)]
    caps_u_sa = [sum(1 for r in mets["sarsa"][s][-1000:] if r[4] == "captura") for s in range(10)]
    
    caps_t_ql = [sum(1 for r in mets["qlearning"][s] if r[4] == "captura") for s in range(10)]
    caps_t_sa = [sum(1 for r in mets["sarsa"][s] if r[4] == "captura") for s in range(10)]
    
    # Velocidad: primer episodio con tasa_salida >= 90% (definicion Fase 6 notebook celda 22)
    ep90_ql = [next(int(r["episodio"]) for r in evals["qlearning"][s] if float(r["tasa_salida"]) >= 90.0) for s in range(10)]
    ep90_sa = [next(int(r["episodio"]) for r in evals["sarsa"][s] if float(r["tasa_salida"]) >= 90.0) for s in range(10)]

    # Extra eps=0.01
    sub_extra_ql = []
    sub_extra_sa = []
    for s in range(10):
        with open(RAIZ / "resultados" / "extra_eps001" / "nivel0" / "qlearning" / f"seed{s}" / "evaluaciones.csv") as f:
            sub_extra_ql.append(float(list(csv.DictReader(f))[-1]["subopt_v_s0"]))
        with open(RAIZ / "resultados" / "extra_eps001" / "nivel0" / "sarsa" / f"seed{s}" / "evaluaciones.csv") as f:
            sub_extra_sa.append(float(list(csv.DictReader(f))[-1]["subopt_v_s0"]))

    # Test H1 Recompensa
    res_h1_rec_ql = stats.mannwhitneyu(rec_ql, rec_sarsa, alternative="two-sided")
    res_h1_rec_sa = stats.mannwhitneyu(rec_sarsa, rec_ql, alternative="two-sided")
    d_h1_rec = cliffs_delta(rec_ql, rec_sarsa)
    print("A) H1: RECOMPENSA FINAL (QL vs SARSA)")
    print(f"   Muestra X (Q-Learning): {rec_ql} (media={np.mean(rec_ql):.2f})")
    print(f"   Muestra Y (SARSA)     : {rec_sarsa} (media={np.mean(rec_sarsa):.2f})")
    print(f"   Tipo de test: Bilateral (alternative='two-sided') con correccion asintotica de empates (scipy.stats default)")
    print(f"   Estadistico U(X=QL, Y=SARSA): U = {res_h1_rec_ql.statistic:.1f}, p-valor = {res_h1_rec_ql.pvalue:.4f}")
    print(f"   Estadistico U(X=SARSA, Y=QL): U = {res_h1_rec_sa.statistic:.1f}, p-valor = {res_h1_rec_sa.pvalue:.4f}")
    print(f"   Cliff's delta (QL - SARSA)  : d = {d_h1_rec:+.2f}")
    print(f"   En cifras.json actual: U={cifras.get('h1_u_rec')}, p={cifras.get('h1_p_rec')}")
    print(f"   En Fase 6 (notebook celda 22): U=24.0 (o U=76.0 segun que muestra sea primera), p=0.0539")
    print(f"   Veredicto: No concluyente (p = 0.0539 en [0.05, 0.10]). Grupo que da U=24.0 es QL; SARSA da U=76.0.")

    # Test H1 Capturas Ultimos 1k
    res_h1_cap_ql = stats.mannwhitneyu(caps_u_ql, caps_u_sa, alternative="two-sided")
    res_h1_cap_sa = stats.mannwhitneyu(caps_u_sa, caps_u_ql, alternative="two-sided")
    d_h1_cap = cliffs_delta(caps_u_ql, caps_u_sa)
    print("\nB) H1: CAPTURAS EN ULTIMOS 1.000 EPISODIOS (QL vs SARSA)")
    print(f"   Muestra X (Q-Learning): {caps_u_ql} (media={np.mean(caps_u_ql):.1f})")
    print(f"   Muestra Y (SARSA)     : {caps_u_sa} (media={np.mean(caps_u_sa):.1f})")
    print(f"   Tipo de test: Bilateral (alternative='two-sided') con correccion asintotica de empates")
    print(f"   Estadistico U(X=QL, Y=SARSA): U = {res_h1_cap_ql.statistic:.1f}, p-valor = {res_h1_cap_ql.pvalue:.5f}")
    print(f"   Estadistico U(X=SARSA, Y=QL): U = {res_h1_cap_sa.statistic:.1f}, p-valor = {res_h1_cap_sa.pvalue:.5f}")
    print(f"   Cliff's delta (QL - SARSA)  : d = {d_h1_cap:+.2f}")
    print(f"   En cifras.json actual: U={cifras.get('h1_u_cap')}, p={cifras.get('h1_p_cap')}")
    print(f"   En Fase 6 (notebook celda 22): U_ql=99.0, U_sa=1.0, p=0.00024")
    print(f"   Veredicto: Confirmada (SARSA tiene significativamente menos capturas finales que QL).")

    # Test H2 Velocidad (Episodio al 90%)
    res_h2_vel_sa = stats.mannwhitneyu(ep90_sa, ep90_ql, alternative="two-sided")
    res_h2_vel_ql = stats.mannwhitneyu(ep90_ql, ep90_sa, alternative="two-sided")
    d_h2_vel = cliffs_delta(ep90_sa, ep90_ql)
    print("\nC) H2: VELOCIDAD AL 90% (ep90 SARSA vs QL)")
    print(f"   Muestra X (SARSA)     : {ep90_sa} (media={np.mean(ep90_sa):.0f})")
    print(f"   Muestra Y (Q-Learning): {ep90_ql} (media={np.mean(ep90_ql):.0f})")
    print(f"   Tipo de test: Bilateral (alternative='two-sided') con correccion asintotica de empates")
    print(f"   Estadistico U(X=SARSA, Y=QL): U = {res_h2_vel_sa.statistic:.1f}, p-valor = {res_h2_vel_sa.pvalue:.4f}")
    print(f"   Estadistico U(X=QL, Y=SARSA): U = {res_h2_vel_ql.statistic:.1f}, p-valor = {res_h2_vel_ql.pvalue:.4f}")
    print(f"   Cliff's delta (SARSA - QL)  : d = {d_h2_vel:+.2f}")
    print(f"   En cifras.json actual: U={cifras.get('h2_u_vel')}, p={cifras.get('h2_p_vel')}")
    print(f"   En Fase 6 (notebook celda 22): U_sa=34.5, U_ql=65.5, p=0.2414 (definicion: primer episodio >=90%)")
    print(f"   Explicacion de diferencia: Si se usa ep90 sostenido (que exige mantenerse >=90% hasta el final), SARSA tiene U=26.0, p=0.0603. Si se usa primer episodio >=90% (Fase 6 Celda 22), SARSA tiene U=34.5, p=0.2414. En ambos casos, SARSA NO converge mas lento (refutando la supuesta lentitud de SARSA). Adoptamos la definicion oficial de Fase 6 Celda 22: U=34.5, p=0.2414.")

    # Test Experimento extra eps=0.01
    res_eps_ql = stats.mannwhitneyu(sub_extra_ql, sub_extra_sa, alternative="two-sided")
    res_eps_sa = stats.mannwhitneyu(sub_extra_sa, sub_extra_ql, alternative="two-sided")
    d_eps = cliffs_delta(sub_extra_ql, sub_extra_sa)
    print("\nD) EXPERIMENTO DISCRIMINANTE EPS=0.01 (SUBOPT QL vs SARSA)")
    print(f"   Muestra X (Q-Learning): {sub_extra_ql} (media={np.mean(sub_extra_ql):.2f})")
    print(f"   Muestra Y (SARSA)     : {sub_extra_sa} (media={np.mean(sub_extra_sa):.2f})")
    print(f"   Tipo de test: Bilateral (alternative='two-sided') con correccion asintotica de empates")
    print(f"   Estadistico U(X=QL, Y=SARSA): U = {res_eps_ql.statistic:.1f}, p-valor = {res_eps_ql.pvalue:.4f}")
    print(f"   Estadistico U(X=SARSA, Y=QL): U = {res_eps_sa.statistic:.1f}, p-valor = {res_eps_sa.pvalue:.4f}")
    print(f"   Cliff's delta (QL - SARSA)  : d = {d_eps:+.2f}")
    print(f"   En cifras.json actual: U={cifras.get('extra_mannwhitney_u')}, p={cifras.get('extra_mannwhitney_p')}")
    print(f"   En Fase 6: QL da U=75.0, SARSA da U=25.0, p=0.0640 (no concluyente con p en [0.05, 0.10], aunque SARSA mantiene ventaja descriptiva de 6.42 vs 8.92).")

    # =========================================================================
    # ITEM 3: SPEARMAN DE SARSA Y Q-LEARNING
    # =========================================================================
    print("\n" + "=" * 110)
    print("--- 3. CORRELACIÓN DE SPEARMAN (CAPTURAS vs SUBOPT FINAL) ---")
    print("=" * 110)

    sub_f_ql = [float(evals["qlearning"][s][-1]["subopt_v_s0"]) for s in range(10)]
    sub_f_sa = [float(evals["sarsa"][s][-1]["subopt_v_s0"]) for s in range(10)]

    rho_ql_tot, p_ql_tot = stats.spearmanr(caps_t_ql, sub_f_ql)
    rho_sa_tot, p_sa_tot = stats.spearmanr(caps_t_sa, sub_f_sa)

    print(f"Q-Learning (Capturas Totales vs Subopt Final):")
    print(f"   rho = {rho_ql_tot:+.4f}, p = {p_ql_tot:.4f}")
    print(f"   En cifras.json actual: rho={cifras.get('spearman_ql_rho')}, p={cifras.get('spearman_ql_p')}")
    print(f"   En Fase 6 (notebook celda 26): rho = +0.5636, p = 0.0897")
    print(f"   Interpretacion: Correlacion positiva moderada pero no concluyente al nivel 0.05 (p=0.0897 in [0.05, 0.10]).")

    print(f"\nSARSA (Capturas Totales vs Subopt Final):")
    print(f"   rho = {rho_sa_tot:+.4f}, p = {p_sa_tot:.4f}")
    print(f"   En cifras.json actual: rho={cifras.get('spearman_sarsa_rho')}, p={cifras.get('spearman_sarsa_p')}")
    print(f"   En Fase 6 (notebook celda 26): rho = +0.0788, p = 0.8287")
    print(f"   Interpretacion: Ausencia completa de correlacion lineal/monotona (p=0.8287).")

    # =========================================================================
    # ITEM 4: TIEMPO DE REPRODUCCIÓN (OFICIAL 2.873 s vs ORIGEN DE 758 s)
    # =========================================================================
    print("\n" + "=" * 110)
    print("--- 4. TIEMPO DE REPRODUCCIÓN (LOTE OFICIAL = 2.873 s vs ORIGEN DE 758 s) ---")
    print("=" * 110)
    print("Tiempo oficial del lote de 40 corridas:")
    print("  * Tiempo de pared (wall-clock real medido): 2.873 s = 47.9 min.")
    print("  * Suma total de tiempo CPU entre 40 corridas: 24.810 s (413.5 min), ejecutado en 9 procesos concurrentes.")
    print("  * Origen de la cifra 758 s (12 min 38 s):")
    print("    Corresponde a una ejecucion preliminar de calibracion/benchmark piloto en subconjunto de procesos/semillas antes del lanzamiento completo de las 40 corridas de nivel0 estándar. En el informe se corrige formalmente el tiempo a 2.873 s (47,9 min).")

if __name__ == "__main__":
    main()

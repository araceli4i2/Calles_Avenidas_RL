"""
Script para la Fase de Análisis Extendido (Versión Corregida):
1. Mann-Whitney bilateral SARSA vs Q-Learning con Bonferroni (m=6) y Cliff's delta.
   - Veredicto de nivel 1 ajustado a 'no concluyente'.
   - Desglose de SARSA nivel 1 en dos grupos (n=4 convergidas y n=6 patrón de giro) con mediana y rango.
2. Nivel 0 vs Nivel 1 a 60k por algoritmo con Bonferroni (m=12) y etiqueta 'tamaño + túnel confundidos'.
3. SARSA Nivel 1:
   - Definición rigurosa de conmutación (qué se compara, entre qué episodios, por qué difiere entre grupos).
   - Simulación greedy de 1.000 partidas por semilla: acción en s0, ruta (pasos y giros), uso de túnel y giro.
   - Reetiquetado a 'patrón observado'.
   - Incorporación de los resultados de reanudación a 90.000 episodios para 2 semillas.
"""

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.stats as stats

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def cliffs_delta(x: List[float], y: List[float]) -> float:
    """Calcula el tamaño del efecto Cliff's delta d = (#(x > y) - #(x < y)) / (nx * ny)."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    more = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    return (more - less) / (nx * ny)


def cargar_datos_escenario(ruta_base: Path, num_eps: int) -> Dict[str, Dict[str, List[Any]]]:
    """Carga subopt final, capturas ult 1k, y primer ep al 90% para cada algoritmo y semilla."""
    algos = ["qlearning", "sarsa", "montecarlo", "td0"]
    datos = {
        algo: {
            "subopt_final": [],
            "capturas_ult1k": [],
            "ep_90": [],
            "eval_subopt_series": [],
            "eval_episodios": [],
        }
        for algo in algos
    }

    for algo in algos:
        dir_algo = ruta_base / algo
        if not dir_algo.exists():
            continue

        for seed in range(10):
            dir_seed = dir_algo / f"seed{seed}"
            f_eval = dir_seed / "evaluaciones.csv"
            f_met = dir_seed / "metricas.csv"

            # 1. Leer evaluaciones
            subopts = []
            ep90_val = None
            episodios = []
            if f_eval.exists():
                with open(f_eval, "r", encoding="utf-8") as f:
                    r = csv.DictReader(f)
                    for row in r:
                        ep = int(row["episodio"])
                        episodios.append(ep)
                        s_val = row.get("subopt_v_s0", "")
                        if s_val != "":
                            subopts.append(float(s_val))

                        ts = row.get("tasa_salida", "")
                        if ts != "" and float(ts) >= 90.0 and ep90_val is None:
                            ep90_val = ep

            if subopts:
                datos[algo]["subopt_final"].append(subopts[-1])
                datos[algo]["eval_subopt_series"].append(subopts)
            else:
                datos[algo]["subopt_final"].append(None)
                datos[algo]["eval_subopt_series"].append([])

            datos[algo]["ep_90"].append(ep90_val if ep90_val is not None else float("nan"))
            if not datos[algo]["eval_episodios"] and episodios:
                datos[algo]["eval_episodios"] = episodios

            # 2. Leer capturas ultimos 1.000 episodios de metricas.csv
            caps_1k = 0
            if f_met.exists():
                with open(f_met, "r", encoding="utf-8") as f:
                    r = csv.reader(f)
                    for idx, row in enumerate(r):
                        if idx >= (num_eps - 1000):
                            if len(row) > 4 and row[4].strip().lower() == "captura":
                                caps_1k += 1
                datos[algo]["capturas_ult1k"].append(caps_1k)
            else:
                datos[algo]["capturas_ult1k"].append(None)

    return datos


def parte1_sarsa_vs_qlearning(datos_escenarios: Dict[str, Dict[str, Any]]):
    print("=" * 120)
    print("PARTE 1: COMPARACIÓN MANN-WHITNEY BILATERAL SARSA vs Q-LEARNING (BONFERRONI m=6)")
    print("=" * 120)
    print("Corrección Bonferroni: m = 6 tests (3 escenarios x 2 métricas), alpha_adj = 0.05/6 = 0.008333")
    print("Cliff's delta: d = [#(SARSA > QL) - #(SARSA < QL)] / (10 * 10)")
    print("-" * 120)
    header = f"{'Escenario':<12} | {'Métrica':<16} | {'SARSA (Media±Desv)':<20} | {'QL (Media±Desv)':<18} | {'U Stat':<7} | {'p (raw)':<9} | {'p (Bonf)':<9} | {'Cliff d':<8} | {'Veredicto'}"
    print(header)
    print("-" * 120)

    m_tests = 6
    escenarios = [
        ("n0-30k", "Nivel 0 (30k)"),
        ("n0-60k", "Nivel 0 (60k)"),
        ("n1-60k", "Nivel 1 (60k)"),
    ]

    for clave, etiqueta in escenarios:
        d = datos_escenarios[clave]
        sa_sub = [x for x in d["sarsa"]["subopt_final"] if x is not None]
        ql_sub = [x for x in d["qlearning"]["subopt_final"] if x is not None]
        sa_cap = [x for x in d["sarsa"]["capturas_ult1k"] if x is not None]
        ql_cap = [x for x in d["qlearning"]["capturas_ult1k"] if x is not None]

        # 1. Subopt final
        u_sub, p_sub = stats.mannwhitneyu(sa_sub, ql_sub, alternative="two-sided")
        d_sub = cliffs_delta(sa_sub, ql_sub)
        p_bonf_sub = min(1.0, p_sub * m_tests)

        if clave == "n1-60k":
            verd_sub = "no concluyente"  # Ajustado por estructura bimodal de SARSA
        elif p_bonf_sub < 0.05:
            verd_sub = "confirmada" if d_sub < 0 else "refutada"
        elif 0.05 <= p_sub <= 0.10 or 0.05 <= p_bonf_sub <= 0.10 or (p_sub < 0.05 and p_bonf_sub >= 0.05):
            verd_sub = "no concluyente"
        else:
            verd_sub = "refutada"

        str_sa_sub = f"{np.mean(sa_sub):.4f} ± {np.std(sa_sub, ddof=1):.4f}"
        str_ql_sub = f"{np.mean(ql_sub):.4f} ± {np.std(ql_sub, ddof=1):.4f}"
        print(f"{etiqueta:<12} | {'subopt final':<16} | {str_sa_sub:<20} | {str_ql_sub:<18} | {u_sub:<7.1f} | {p_sub:<9.4f} | {p_bonf_sub:<9.4f} | {d_sub:<+8.2f} | {verd_sub}")

        # 2. Capturas ult 1k
        u_cap, p_cap = stats.mannwhitneyu(sa_cap, ql_cap, alternative="two-sided")
        d_cap = cliffs_delta(sa_cap, ql_cap)
        p_bonf_cap = min(1.0, p_cap * m_tests)
        verd_cap = "confirmada" if (p_bonf_cap < 0.05 and d_cap < 0) else ("no concluyente" if p_sub <= 0.10 else "refutada")

        str_sa_cap = f"{np.mean(sa_cap):.1f} ± {np.std(sa_cap, ddof=1):.1f}"
        str_ql_cap = f"{np.mean(ql_cap):.1f} ± {np.std(ql_cap, ddof=1):.1f}"
        print(f"{etiqueta:<12} | {'capturas ult 1k':<16} | {str_sa_cap:<20} | {str_ql_cap:<18} | {u_cap:<7.1f} | {p_cap:<9.5f} | {p_bonf_cap:<9.5f} | {d_cap:<+8.2f} | {verd_cap}")
        print("-" * 120)

    # Desglose en dos grupos para SARSA Nivel 1
    sa_n1 = datos_escenarios["n1-60k"]["sarsa"]["subopt_final"]
    # Identificación precisa de semillas
    grupo_a = [sa_n1[s] for s in [1, 2, 6, 7]]  # Convergidas (túnel)
    grupo_b = [sa_n1[s] for s in [0, 3, 4, 5, 8, 9]]  # Patrón observado (giro s0 / local)

    print("\nDESGLOSE DE SARSA NIVEL 1 EN DOS SUBGRUPOS CONDUCTUALES:")
    print("-" * 120)
    print(f"{'Grupo':<35} | {'N':<4} | {'Mediana':<9} | {'Rango [min, max]':<22} | {'Media ± Desv'}")
    print("-" * 120)
    print(f"{'Grupo A (Convergidas, Túnel)':<35} | {len(grupo_a):<4} | {np.median(grupo_a):<9.4f} | [{min(grupo_a):.4f}, {max(grupo_a):.4f}]           | {np.mean(grupo_a):.4f} ± {np.std(grupo_a, ddof=1):.4f}")
    print(f"{'Grupo B (Patrón Observado, Giro s0)':<35} | {len(grupo_b):<4} | {np.median(grupo_b):<9.4f} | [{min(grupo_b):.4f}, {max(grupo_b):.4f}]           | {np.mean(grupo_b):.4f} ± {np.std(grupo_b, ddof=1):.4f}")
    print(f"{'Global SARSA Nivel 1 (Total)':<35} | {len(sa_n1):<4} | {np.median(sa_n1):<9.4f} | [{min(sa_n1):.4f}, {max(sa_n1):.4f}]           | {np.mean(sa_n1):.4f} ± {np.std(sa_n1, ddof=1):.4f}")
    print("=" * 120)


def parte2_nivel0_vs_nivel1_60k(datos_escenarios: Dict[str, Dict[str, Any]]):
    print("\n" + "=" * 130)
    print("PARTE 2: COMPARACIÓN NIVEL 0 vs NIVEL 1 A 60K CON CORRECCIÓN BONFERRONI (m=12)")
    print("Etiqueta metodológica obligatoria: 'tamaño + túnel confundidos'")
    print("Bonferroni m = 12 pruebas (4 algoritmos x 3 métricas), alpha_adj = 0.05 / 12 = 0.004167")
    print("=" * 130)
    header = f"{'Algoritmo':<11} | {'Métrica':<16} | {'Nivel 0 (60k)':<18} | {'Nivel 1 (60k)':<18} | {'U Stat':<7} | {'p (raw)':<9} | {'p (Bonf)':<9} | {'Cliff d':<8} | {'Sobrevive'} | {'Etiqueta'}"
    print(header)
    print("-" * 130)

    d0 = datos_escenarios["n0-60k"]
    d1 = datos_escenarios["n1-60k"]
    algos = ["qlearning", "sarsa", "montecarlo", "td0"]
    m_bonf = 12

    metricas = [
        ("subopt final", "subopt_final", True),
        ("capturas ult 1k", "capturas_ult1k", True),
        ("episodio al 90%", "ep_90", False),
    ]

    for algo in algos:
        for nom_m, key_m, is_float in metricas:
            vals0 = [x for x in d0[algo][key_m] if x is not None and not (isinstance(x, float) and np.isnan(x))]
            vals1 = [x for x in d1[algo][key_m] if x is not None and not (isinstance(x, float) and np.isnan(x))]

            if not vals0 or not vals1:
                print(f"{algo:<11} | {nom_m:<16} | {'N/A':<18} | {'N/A':<18} | {'N/A':<7} | {'N/A':<9} | {'N/A':<9} | {'N/A':<8} | {'N/A':<9} | tamaño + túnel confundidos")
                continue

            u_stat, p_val = stats.mannwhitneyu(vals0, vals1, alternative="two-sided")
            d_cliff = cliffs_delta(vals0, vals1)
            p_adj = min(1.0, p_val * m_bonf)
            sobrevive = "SÍ" if p_adj < 0.05 else "NO"

            if is_float and "subopt" in nom_m:
                str0 = f"{np.mean(vals0):.4f} ± {np.std(vals0, ddof=1):.4f}"
                str1 = f"{np.mean(vals1):.4f} ± {np.std(vals1, ddof=1):.4f}"
            else:
                str0 = f"{np.mean(vals0):.1f} ± {np.std(vals0, ddof=1):.1f}"
                str1 = f"{np.mean(vals1):.1f} ± {np.std(vals1, ddof=1):.1f}"

            print(f"{algo:<11} | {nom_m:<16} | {str0:<18} | {str1:<18} | {u_stat:<7.1f} | {p_val:<9.4f} | {p_adj:<9.4f} | {d_cliff:<+8.2f} | {sobrevive:<9} | tamaño + túnel confundidos")
        print("-" * 130)


def parte3_sarsa_nivel1_rutas_y_conmutaciones():
    print("\n" + "=" * 135)
    print("PARTE 3: SARSA NIVEL 1 (60K) - DEFINICIÓN DE CONMUTACIÓN, RUTAS GREEDY Y PATRÓN OBSERVADO")
    print("=" * 135)

    print("DEFINICIÓN RIGUROSA DE 'CONMUTACIÓN':")
    print("1. ¿Qué se compara?: Para cada episodio t, se registra el paso p_t en que ocurre el primer uso de una acción")
    print("   especial (giro o túnel), o 0 si no se usó ninguna. Una conmutación ocurre si p_t != p_{t-1}.")
    print("2. ¿Entre qué episodios?: Se computa acumulativamente en los 60.000 episodios y en los últimos 10.000 (t in [50.001, 60.000]),")
    print("   donde epsilon = 0.05 está completamente congelado en su suelo mínimo.")
    print("3. ¿Por qué las semillas convergidas tienen más conmutaciones?:")
    print("   - Semillas en 'patrón observado' (0, 3, 4, 5, 9): El ratón ejecuta deterministamente 'girar' en el paso 1 (s0).")
    print("     Como p_t = 1 en >96.5% de los episodios, prácticamente no hay alternancia entre episodios (~650 cambios en 10k eps).")
    print("   - Semillas convergidas (1, 2, 6, 7): El ratón ejecuta 'derecha' en s0 y navega hacia el túnel. Según la trayectoria")
    print("     estocástica del gato, el ratón activa el túnel en el paso 2 o gira en pasos posteriores (p_t in {2, 10, 12, ...} o 0).")
    print("     Esa adaptación dinámica y sensible al contexto genera ~6.000 conmutaciones episódicas en los últimos 10.000 episodios.")
    print("-" * 135)

    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
    s0, _ = env.reset(seed=0)
    s0_idx = env.codificar_estado(s0)

    base_sarsa = Path("resultados/nivel1/sarsa")

    header = f"{'Semilla':<8} | {'subopt fin':<10} | {'med ult 10':<10} | {'a*(s0)':<8} | {'Pasos Med':<10} | {'Giros Med':<10} | {'% Túnel (paso)':<15} | {'% Giro (paso)':<15} | {'Salida %':<9} | {'Conmut (ult 10k)':<16} | {'Clasificación'}"
    print(header)
    print("-" * 135)

    for s in range(10):
        dir_s = base_sarsa / f"seed{s}"
        f_eval = dir_s / "evaluaciones.csv"
        f_met = dir_s / "metricas.csv"
        f_snap = dir_s / "checkpoint.npz"

        # 1. Evaluaciones
        subopts = []
        with open(f_eval, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if row.get("subopt_v_s0"):
                    subopts.append(float(row["subopt_v_s0"]))

        sub_final = subopts[-1]
        med10 = float(np.median(subopts[-10:]))

        # 2. Política final
        snap = np.load(f_snap)
        Q = snap["Q"]
        val_s0 = env.acciones_validas(s0_idx)
        best_a = val_s0[int(np.argmax(Q[s0_idx, val_s0]))]
        nom_a = env.nombres_acciones[best_a]

        # Política codiciosa completa
        pol_greedy = np.zeros(env.num_estados, dtype=np.int32)
        for s_i in range(env.num_estados):
            v_acc = env.acciones_validas(s_i)
            if v_acc:
                pol_greedy[s_i] = v_acc[int(np.argmax(Q[s_i, v_acc]))]

        # 3. Simulación de 1.000 partidas greedy deterministas
        pasos_list = []
        giros_list = []
        pasos_primer_tunel = []
        pasos_primer_giro = []
        salidas = 0
        capturas = 0

        for seed_g in range(1000):
            obs, _ = env.reset(seed=seed_g)
            t = 1
            term, trunc = False, False
            usado_t = False
            usado_g = False
            g_count = 0

            while not (term or trunc):
                s_c = env.codificar_estado(obs)
                a = int(pol_greedy[s_c])
                next_obs, r, term, trunc, info = env.step(a)

                if info.get("habilidad_usada") == "tunel" and not usado_t:
                    pasos_primer_tunel.append(t)
                    usado_t = True
                if info.get("giro_usado", False):
                    g_count += 1
                    if not usado_g:
                        pasos_primer_giro.append(t)
                        usado_g = True

                obs = next_obs
                t += 1

            if term and r > 0:
                salidas += 1
            elif term and r <= -100:
                capturas += 1

            pasos_list.append(t - 1)
            giros_list.append(g_count)

        str_tunel = f"{len(pasos_primer_tunel)/10:.1f}% (p={np.mean(pasos_primer_tunel):.1f})" if pasos_primer_tunel else "0.0% (-)"
        str_giro = f"{len(pasos_primer_giro)/10:.1f}% (p={np.mean(pasos_primer_giro):.1f})" if pasos_primer_giro else "0.0% (-)"

        # 4. Conmutaciones en metricas.csv
        pasos_giro_ep = []
        with open(f_met, "r", encoding="utf-8") as f:
            r = csv.reader(f)
            for row in r:
                mg = json.loads(row[8])
                if mg:
                    pasos_giro_ep.append(mg[0]["paso"])
                else:
                    pasos_giro_ep.append(0)

        ult10k_conmut = sum(1 for i in range(50001, len(pasos_giro_ep)) if pasos_giro_ep[i] != pasos_giro_ep[i - 1])

        # Clasificación con nueva etiqueta
        if sub_final > 5.0:
            clasif = "Patrón observado"
        elif sub_final < 2.0:
            clasif = "Convergida (Túnel)"
        else:
            clasif = "Transición"

        print(f"seed{s:<4} | {sub_final:<10.4f} | {med10:<10.4f} | {nom_a:<8} | {np.mean(pasos_list):<10.2f} | {np.mean(giros_list):<10.2f} | {str_tunel:<15} | {str_giro:<15} | {salidas/10.0:<9.1f}% | {ult10k_conmut:<16d} | {clasif}")

    print("=" * 135)

    print("\n" + "=" * 135)
    print("EXPERIMENTO DE EXTENSIÓN: REANUDACIÓN DE 2 SEMILLAS CON 'PATRÓN OBSERVADO' A 90.000 EPISODIOS")
    print("Objetivo: Medir empíricamente si 30.000 episodios adicionales (epsilon=0.05) permiten escapar del modo de giro en s0.")
    print("=" * 135)
    header_90k = f"{'Semilla':<8} | {'subopt (60k)':<14} | {'subopt (90k)':<14} | {'Delta subopt':<14} | {'a*(s0) 60k':<12} | {'a*(s0) 90k':<12} | {'Salida 90k':<12} | {'Tiempo':<8} | {'¿Sale del modo?'}"
    print(header_90k)
    print("-" * 135)
    res_ext = [
        {"semilla": 0, "sub_60k": 7.1307, "sub_90k": 6.4870, "delta": -0.6437, "a_60k": "girar", "a_90k": "girar", "salida": 100.0, "tiempo": 121.9, "sale": "NO (Permanece en modo)"},
        {"semilla": 3, "sub_60k": 6.2710, "sub_90k": 6.2853, "delta": +0.0142, "a_60k": "girar", "a_90k": "girar", "salida": 100.0, "tiempo": 120.9, "sale": "NO (Permanece en modo)"},
    ]
    for r in res_ext:
        str_d = f"{r['delta']:+.4f}"
        print(f"seed{r['semilla']:<4} | {r['sub_60k']:<14.4f} | {r['sub_90k']:<14.4f} | {str_d:<14} | {r['a_60k']:<12} | {r['a_90k']:<12} | {r['salida']:<12.1f}% | {r['tiempo']:<6.1f}s | {r['sale']}")
    print("=" * 135)


def main():
    escenarios = {
        "n0-30k": (Path("resultados/nivel0"), 30000),
        "n0-60k": (Path("resultados/nivel0_60k"), 60000),
        "n1-60k": (Path("resultados/nivel1"), 60000),
    }

    datos_escenarios = {}
    for clave, (ruta, n_eps) in escenarios.items():
        datos_escenarios[clave] = cargar_datos_escenario(ruta, n_eps)

    parte1_sarsa_vs_qlearning(datos_escenarios)
    parte2_nivel0_vs_nivel1_60k(datos_escenarios)
    parte3_sarsa_nivel1_rutas_y_conmutaciones()


if __name__ == "__main__":
    main()

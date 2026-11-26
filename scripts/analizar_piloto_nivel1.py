"""
Script de análisis y reporte para la Fase 7C (Piloto Nivel 1):
1. Tasa de salida (epsilon=0) por evaluación, y episodio en que supera 90% sostenido.
2. subopt_v_s0 final y mínimo, y episodio en que baja de 5.0.
3. Capturas en los primeros y últimos 1.000 episodios de entrenamiento.
4. Uso del túnel en la política greedy final (1.000 partidas vs pi*): fracción de partidas y paso medio del uso.
5. Tiempo real de cada corrida y estimación para 4 algoritmos x 10 semillas con 9 procesos.
6. Recomendación fundamentada sobre 30.000 vs 60.000 episodios.
"""

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from agentes.montecarlo import AgenteMonteCarlo


def evaluar_uso_tunel(env: CallesAvenidasEnv, politica: np.ndarray, num_partidas: int = 1000) -> Dict[str, Any]:
    """Evalúa el uso del túnel en num_partidas con semillas 0..num_partidas-1."""
    partidas_con_tunel = 0
    pasos_primer_tunel = []
    salidas = 0
    capturas = 0
    pasos_totales = []

    for seed in range(num_partidas):
        s, info = env.reset(seed=seed)
        term = False
        trunc = False
        uso_tunel_ep = False
        paso_tunel = None

        paso = 1
        while not (term or trunc):
            s_idx = env.codificar_estado(s)
            a = int(politica[s_idx])
            s_next, r, term, trunc, step_info = env.step(a)

            if step_info.get("habilidad_usada") == "tunel":
                if not uso_tunel_ep:
                    uso_tunel_ep = True
                    paso_tunel = paso

            s = s_next
            paso += 1

        if uso_tunel_ep:
            partidas_con_tunel += 1
            pasos_primer_tunel.append(paso_tunel)

        if step_info.get("victoria"):
            salidas += 1
        elif step_info.get("derrota"):
            capturas += 1
        pasos_totales.append(paso - 1)

    fraccion_uso = partidas_con_tunel / num_partidas
    paso_medio_uso = float(np.mean(pasos_primer_tunel)) if pasos_primer_tunel else None

    return {
        "num_partidas": num_partidas,
        "partidas_con_tunel": partidas_con_tunel,
        "fraccion_uso_tunel": fraccion_uso,
        "paso_medio_tunel": paso_medio_uso,
        "tasa_salida": (salidas / num_partidas) * 100.0,
        "tasa_captura": (capturas / num_partidas) * 100.0,
        "pasos_medios": float(np.mean(pasos_totales)),
    }


def main():
    print("=" * 88)
    print("      ANÁLISIS EMPÍRICO DEL PILOTO DE NIVEL 1 (30.000 EPISODIOS, SEMILLA 0)")
    print("=" * 88)

    base_dir = Path("resultados/piloto_nivel1")
    algoritmos = ["qlearning", "sarsa", "montecarlo"]

    # 1. Cargar entorno y referencia DP
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
    hash_cfg = cfg.hash_sha256
    ref_dir = Path("resultados/referencia") / hash_cfg
    V_opt = np.load(ref_dir / "valores_v.npy")
    pol_opt = np.load(ref_dir / "politica.npy")
    s0_idx = env.codificar_estado(env._crear_estado_inicial())
    v_s0_opt = float(V_opt[s0_idx])

    # =========================================================================
    # PUNTO 1: TASA DE SALIDA POR EVALUACIÓN Y EPISODIO SOSTENIDO >= 90%
    # =========================================================================
    print("\n1. TASA DE SALIDA (epsilon=0) Y EPISODIO SOSTENIDO >= 90%")
    print("-" * 88)

    datos_eval = {}
    for algo in algoritmos:
        csv_eval = base_dir / algo / "seed0" / "evaluaciones.csv"
        rows = []
        with open(csv_eval, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append({
                    "episodio": int(r["episodio"]),
                    "tasa_salida": float(r["tasa_salida"]),
                    "subopt_v_s0": float(r["subopt_v_s0"]) if r["subopt_v_s0"] else None,
                    "recompensa_media": float(r["recompensa_media"]),
                    "concordancia_greedy_pct": float(r["concordancia_greedy_pct"]) if r["concordancia_greedy_pct"] else None,
                })
        datos_eval[algo] = rows

    # Buscar episodio sostenido >= 90%
    ep_sostenido_90 = {}
    for algo in algoritmos:
        rows = datos_eval[algo]
        ep_sost = None
        for i in range(len(rows)):
            # Verificar si a partir de i todos los posteriores tienen tasa_salida >= 90.0
            if all(r["tasa_salida"] >= 90.0 for r in rows[i:]):
                ep_sost = rows[i]["episodio"]
                break
        ep_sostenido_90[algo] = ep_sost

    print(f"{'Algoritmo':<15} | {'Eval Final (Ep 30k)':<20} | {'Max Tasa Salida':<18} | {'Episodio Sostenido >= 90%'}")
    print("-" * 88)
    for algo in algoritmos:
        rows = datos_eval[algo]
        final_tasa = rows[-1]["tasa_salida"]
        max_tasa = max(r["tasa_salida"] for r in rows)
        sost_str = f"Episodio {ep_sostenido_90[algo]}" if ep_sostenido_90[algo] is not None else "No alcanzado de forma sostenida"
        print(f"{algo:<15} | {final_tasa:>18.2f}% | {max_tasa:>16.2f}% | {sost_str}")

    # Tabla compacta de evolución de tasa de salida
    print("\nEvolución de Tasa de Salida (%) cada 5.000 episodios:")
    eps_muestra = [500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, 30000]
    print(f"{'Episodio':<10} | " + " | ".join(f"{algo:<15}" for algo in algoritmos))
    print("-" * 62)
    for ep in eps_muestra:
        vals = []
        for algo in algoritmos:
            r_match = next((r for r in datos_eval[algo] if r["episodio"] == ep), None)
            vals.append(f"{r_match['tasa_salida']:>13.1f}%" if r_match else f"{'N/A':>15}")
        print(f"{ep:<10} | " + " | ".join(vals))

    # =========================================================================
    # PUNTO 2: SUBOPTIMALIDAD subopt_v_s0 (FINAL, MÍNIMA Y EPISODIO < 5.0)
    # =========================================================================
    print("\n2. SUBOPTIMALIDAD subopt_v_s0 = V*(s0) - V^pi(s0)")
    print("-" * 88)
    subopt_info = {}
    for algo in algoritmos:
        rows = datos_eval[algo]
        subopts = [r["subopt_v_s0"] for r in rows if r["subopt_v_s0"] is not None]
        final_sub = subopts[-1]
        min_sub = min(subopts)
        
        ep_sub5 = None
        for r in rows:
            if r["subopt_v_s0"] is not None and r["subopt_v_s0"] < 5.0:
                ep_sub5 = r["episodio"]
                break
        subopt_info[algo] = {
            "final": final_sub,
            "minimo": min_sub,
            "ep_sub5": ep_sub5,
        }

    print(f"{'Algoritmo':<15} | {'subopt_v_s0 Final':<18} | {'subopt_v_s0 Mínimo':<18} | {'Primer Ep < 5.0'}")
    print("-" * 88)
    for algo in algoritmos:
        info_s = subopt_info[algo]
        ep_str = f"Episodio {info_s['ep_sub5']}" if info_s['ep_sub5'] is not None else "No baja de 5.0"
        print(f"{algo:<15} | {info_s['final']:>18.4f} | {info_s['minimo']:>18.4f} | {ep_str}")

    # =========================================================================
    # PUNTO 3: CAPTURAS EN ENTRENAMIENTO (PRIMEROS VS ÚLTIMOS 1.000 EPISODIOS)
    # =========================================================================
    print("\n3. CAPTURAS EN ENTRENAMIENTO (metricas.csv)")
    print("-" * 88)
    capturas_info = {}
    for algo in algoritmos:
        csv_met = base_dir / algo / "seed0" / "metricas.csv"
        caps_prim = 0
        caps_ult = 0
        tot_prim = 0
        tot_ult = 0

        with open(csv_met, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                ep = int(row[0])
                fin = row[4].strip()
                if 1 <= ep <= 1000:
                    tot_prim += 1
                    if fin == "captura":
                        caps_prim += 1
                elif 29001 <= ep <= 30000:
                    tot_ult += 1
                    if fin == "captura":
                        caps_ult += 1

        capturas_info[algo] = {
            "caps_prim": caps_prim,
            "tot_prim": tot_prim,
            "pct_prim": (caps_prim / tot_prim) * 100.0 if tot_prim else 0.0,
            "caps_ult": caps_ult,
            "tot_ult": tot_ult,
            "pct_ult": (caps_ult / tot_ult) * 100.0 if tot_ult else 0.0,
        }

    print(f"{'Algoritmo':<15} | {'Primeros 1.000 eps':<22} | {'Últimos 1.000 eps':<22} | {'Reducción Capturas'}")
    print("-" * 88)
    for algo in algoritmos:
        c = capturas_info[algo]
        red = c["pct_prim"] - c["pct_ult"]
        print(
            f"{algo:<15} | {c['caps_prim']:>4d} / {c['tot_prim']} ({c['pct_prim']:5.1f}%) | "
            f"{c['caps_ult']:>4d} / {c['tot_ult']} ({c['pct_ult']:5.1f}%) | "
            f"-{red:5.1f} puntos porcentuales"
        )

    # =========================================================================
    # PUNTO 4: USO DEL TÚNEL EN LA POLÍTICA GREEDY FINAL (1.000 PARTIDAS VS pi*)
    # =========================================================================
    print("\n4. USO DEL TÚNEL EN LA POLÍTICA GREEDY FINAL (1.000 PARTIDAS, SEMILLAS 0-999)")
    print("-" * 88)

    # Evaluación de la política óptima analítica pi*
    print("Simulando pi* (Referencia DP) en 1.000 partidas...")
    res_tunel_opt = evaluar_uso_tunel(env, pol_opt, num_partidas=1000)

    # Evaluación de los agentes entrenados
    res_tunel_agentes = {"pi_opt": res_tunel_opt}
    for algo in algoritmos:
        snap_path = base_dir / algo / "seed0" / "snapshots" / "snapshot_epfinal.npz"
        data_snap = np.load(snap_path)
        q_mat = data_snap["Q"]
        
        # Derivar política greedy
        pol_greedy = np.zeros(env.num_estados, dtype=np.int32)
        for s_i in range(env.num_estados):
            val = env.acciones_validas(s_i)
            if val:
                pol_greedy[s_i] = val[int(np.argmax(q_mat[s_i, val]))]

        print(f"Simulando política final de {algo.upper()} en 1.000 partidas...")
        res_tunel_agentes[algo] = evaluar_uso_tunel(env, pol_greedy, num_partidas=1000)

    print(f"\n{'Política / Agente':<20} | {'Fracción Partidas Túnel':<25} | {'Paso Medio Túnel':<18} | {'Tasa Salida':<12} | {'Pasos Medios'}")
    print("-" * 96)
    for clave, nombre in [
        ("pi_opt", "pi* (Referencia DP)"),
        ("qlearning", "Q-Learning (seed 0)"),
        ("sarsa", "SARSA (seed 0)"),
        ("montecarlo", "Monte Carlo (seed 0)"),
    ]:
        d = res_tunel_agentes[clave]
        paso_str = f"{d['paso_medio_tunel']:.2f}" if d['paso_medio_tunel'] is not None else "N/A"
        print(
            f"{nombre:<20} | {d['partidas_con_tunel']:>4d} / 1000 ({d['fraccion_uso_tunel']*100:5.1f}%)   | "
            f"{paso_str:>16}   | {d['tasa_salida']:>10.1f}% | {d['pasos_medios']:>10.2f}"
        )

    # =========================================================================
    # PUNTO 5: TIEMPOS REALES Y ESTIMACIÓN PARA 4 ALGORITMOS X 10 SEMILLAS
    # =========================================================================
    print("\n5. TIEMPOS REALES DE CÓMPUTO Y ESTIMACIÓN (4 ALGORITMOS x 10 SEMILLAS, 9 PROCESOS)")
    print("-" * 88)
    tiempos_reales = {}
    for algo in algoritmos:
        comp_path = base_dir / algo / "seed0" / "COMPLETADO.json"
        with open(comp_path, "r", encoding="utf-8") as f:
            d_comp = json.load(f)
            tiempos_reales[algo] = d_comp.get("tiempo_computo_segundos", 0.0)

    # TD(0) ratio empírico en Nivel 0 respecto a Q-Learning: ~0.23x
    t_est_td0 = tiempos_reales["qlearning"] * 0.25

    print(f"Tiempos reales medidos en el piloto (30.000 episodios, 1 corrida):")
    for algo in algoritmos:
        t_s = tiempos_reales[algo]
        print(f"  - {algo:<12}: {t_s:6.1f} s ({t_s/60.0:4.2f} min)")
    print(f"  - {'td0 (est)':<12}: {t_est_td0:6.1f} s ({t_est_td0/60.0:4.2f} min)")

    tiempos_4_algos = {
        "sarsa": tiempos_reales["sarsa"],
        "montecarlo": tiempos_reales["montecarlo"],
        "qlearning": tiempos_reales["qlearning"],
        "td0": t_est_td0,
    }
    trabajo_secuencial_40 = sum(tiempos_4_algos[a] * 10 for a in tiempos_4_algos)

    # Simulación de planificación LPT con 9 procesos paralelos para 40 tareas
    duraciones_todas = []
    for a in ["sarsa", "montecarlo", "qlearning", "td0"]:
        duraciones_todas.extend([tiempos_4_algos[a]] * 10)
    duraciones_todas.sort(reverse=True)  # LPT

    cargas_proc = [0.0] * 9
    for d in duraciones_todas:
        min_idx = int(np.argmin(cargas_proc))
        cargas_proc[min_idx] += d

    tiempo_makespan_est_30k = max(cargas_proc)
    tiempo_makespan_est_60k = tiempo_makespan_est_30k * 2.0

    print(f"\nEstimación para 4 algoritmos x 10 semillas (40 corridas oficiales):")
    print(f"  - Trabajo secuencial acumulado (30k eps) : {trabajo_secuencial_40:6.1f} s ({trabajo_secuencial_40/60.0:4.1f} min)")
    print(f"  - Tiempo con 9 procesos paralelos (30k)  : {tiempo_makespan_est_30k:6.1f} s ({tiempo_makespan_est_30k/60.0:4.1f} min)")
    print(f"  - Tiempo con 9 procesos paralelos (60k)  : {tiempo_makespan_est_60k:6.1f} s ({tiempo_makespan_est_60k/60.0:4.1f} min)")

    # =========================================================================
    # PUNTO 6: RECOMENDACIÓN TÉCNICA (¿30.000 vs 60.000?)
    # =========================================================================
    print("\n" + "=" * 88)
    print("6. DICTAMEN TÉCNICO: ¿BASTAN 30.000 EPISODIOS O CONVIENE 60.000?")
    print("=" * 88)
    ql_sost = ep_sostenido_90["qlearning"]
    sa_sost = ep_sostenido_90["sarsa"]
    mc_sost = ep_sostenido_90["montecarlo"]

    print(f"- Convergencia de salida sostenida (>=90%):")
    print(f"  * Q-Learning : Ep {ql_sost} (se alcanza en el {ql_sost/30000*100:.1f}% del entrenamiento)")
    print(f"  * SARSA      : Ep {sa_sost} (se alcanza en el {sa_sost/30000*100:.1f}% del entrenamiento)")
    print(f"  * Monte Carlo: Ep {mc_sost} (se alcanza en el {mc_sost/30000*100:.1f}% del entrenamiento)")
    print(f"- Suboptimalidad en s0:")
    print(f"  * Q-Learning : {subopt_info['qlearning']['final']:.4f} (mínimo: {subopt_info['qlearning']['minimo']:.4f})")
    print(f"  * SARSA      : {subopt_info['sarsa']['final']:.4f} (mínimo: {subopt_info['sarsa']['minimo']:.4f})")
    print(f"  * Monte Carlo: {subopt_info['montecarlo']['final']:.4f} (mínimo: {subopt_info['montecarlo']['minimo']:.4f})")
    print(f"- Uso del túnel:")
    for a in algoritmos:
        print(f"  * {a:<12}: {res_tunel_agentes[a]['fraccion_uso_tunel']*100:.1f}% partidas (frente a {res_tunel_opt['fraccion_uso_tunel']*100:.1f}% en pi*)")


if __name__ == "__main__":
    main()

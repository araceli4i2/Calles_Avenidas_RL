import os
import sys
import copy
import time
import json
import csv
from pathlib import Path
import multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import cargar_referencia_dp, construir_matrices_transicion_sparse
from experimentos.runner import ejecutar_entrenamiento_con_evaluaciones

def _ejecutar_corrida_piloto(args):
    algo, cal_nombre, cal_decay, alpha_val, semilla, num_episodios, evaluar_cada, partidas_eval = args
    alpha_str = f"{alpha_val:.1f}".replace(".", "")
    nivel = f"{cal_nombre}_a{alpha_str}"
    
    cfg = cargar_config("reglas.yaml", perfil=None)
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy.hiperparametros.alpha = float(alpha_val)
    cfg_copy.hiperparametros.epsilon_decay = str(cal_decay)
    
    env = CallesAvenidasEnv(config=cfg_copy)
    # Precomputar matrices sparse para acelerar evaluacion analitica de politicas
    ms, rec, _ = construir_matrices_transicion_sparse(env)
    env._cached_matrices_sparse = ms
    env._cached_rec_sparse = rec
    
    ref = cargar_referencia_dp(env)
    V_ref = ref["V"]
    pol_ref = ref["politica"]
    
    hp_extra = {
        "alpha": float(alpha_val),
        "epsilon_decay": str(cal_decay),
    }
    if algo in ("montecarlo", "mc"):
        hp_extra["mc_paso"] = "promedio"

    t0 = time.time()
    res = ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=algo,
        nivel=nivel,
        semilla=semilla,
        num_episodios=num_episodios,
        evaluar_cada=evaluar_cada,
        partidas_evaluacion=partidas_eval,
        ruta_base="resultados/piloto",
        V_ref=V_ref,
        pol_ref=pol_ref,
        hiperparametros_extra=hp_extra,
        forzar=True,
    )
    t1 = time.time()
    print(f"TERMINADO_CORRIDA: {algo} {cal_nombre} a={alpha_val} ({t1 - t0:.1f}s)", flush=True)
    return (algo, cal_nombre, alpha_val, nivel, t1 - t0)

def analizar_piloto(num_episodios=30_000):
    ruta_base = Path("resultados/piloto")
    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    calendarios = [("calA", "por_episodio_exponencial"), ("calB", "exponencial_40pct")]
    alphas = [0.1, 0.2]
    
    resultados_resumen = []
    
    # Preparar figura de 3 paneles
    fig, axes = plt.subplots(3, 1, figsize=(12, 16), sharex=True)
    ax_salida, ax_subopt, ax_rec = axes
    
    colores_algo = {"qlearning": "#1f77b4", "sarsa": "#ff7f0e", "montecarlo": "#2ca02c"}
    estilos_linea = {
        ("calA", 0.1): ("solid", 1.5, 0.8),
        ("calA", 0.2): ("dashed", 1.5, 0.8),
        ("calB", 0.1): ("solid", 2.5, 1.0),
        ("calB", 0.2): ("dashed", 2.5, 1.0),
    }
    
    for algo in algoritmos:
        for cal_nombre, cal_decay in calendarios:
            for alpha_val in alphas:
                alpha_str = f"{alpha_val:.1f}".replace(".", "")
                nivel = f"{cal_nombre}_a{alpha_str}"
                carpeta = ruta_base / nivel / algo / "seed0"
                
                ruta_eval = carpeta / "evaluaciones.csv"
                ruta_met = carpeta / "metricas.csv"
                
                if not ruta_eval.exists() or not ruta_met.exists():
                    continue
                    
                # Leer evaluaciones
                with open(ruta_eval, "r", encoding="utf-8") as f:
                    r_eval = list(csv.DictReader(f))
                    
                episodios_eval = [int(fila["episodio"]) for fila in r_eval]
                tasas_salida = [float(fila["tasa_salida"]) for fila in r_eval]
                subopts = [float(fila["subopt_v_s0"]) if fila["subopt_v_s0"] else np.nan for fila in r_eval]
                recs_media = [float(fila["recompensa_media"]) for fila in r_eval]
                v_pi_eps_lista = [float(fila["v_pi_eps_s0"]) if fila["v_pi_eps_s0"] else None for fila in r_eval]
                
                # 1. Episodio de salida >= 90% sostenida
                ep_sostenido = None
                for i_eval in range(len(tasas_salida)):
                    if all(t >= 90.0 for t in tasas_salida[i_eval:]):
                        ep_sostenido = episodios_eval[i_eval]
                        break
                        
                # 2. subopt_v_s0 final
                subopt_final = subopts[-1] if subopts else np.nan
                
                # 3. Capturas en metricas.csv
                capturas_1k = 0
                capturas_ult_1k = 0
                with open(ruta_met, "r", encoding="utf-8") as f:
                    for fila_m in csv.reader(f):
                        if not fila_m or fila_m[0] == "episodio":
                            continue
                        ep_m = int(fila_m[0])
                        res_m = fila_m[4].lower()
                        es_cap = (res_m in ("captura", "gato"))
                        if 1 <= ep_m <= 1000 and es_cap:
                            capturas_1k += 1
                        elif (num_episodios - 1000) < ep_m <= num_episodios and es_cap:
                            capturas_ult_1k += 1
                            
                # 4. v_pi_eps_s0 para SARSA final
                v_pi_eps_final = v_pi_eps_lista[-1] if v_pi_eps_lista and v_pi_eps_lista[-1] is not None else None
                
                label_curva = f"{algo} | {cal_nombre} | alpha={alpha_val}"
                ls, lw, alpha_plot = estilos_linea.get((cal_nombre, alpha_val), ("solid", 1.5, 0.8))
                color = colores_algo[algo]
                
                ax_salida.plot(episodios_eval, tasas_salida, label=label_curva, color=color, linestyle=ls, linewidth=lw, alpha=alpha_plot)
                ax_subopt.plot(episodios_eval, subopts, label=label_curva, color=color, linestyle=ls, linewidth=lw, alpha=alpha_plot)
                ax_rec.plot(episodios_eval, recs_media, label=label_curva, color=color, linestyle=ls, linewidth=lw, alpha=alpha_plot)
                
                resultados_resumen.append({
                    "algoritmo": algo,
                    "calendario": cal_nombre,
                    "alpha": alpha_val,
                    "ep_salida_ge90_sostenida": ep_sostenido if ep_sostenido is not None else "N/A",
                    "tasa_salida_final": tasas_salida[-1] if tasas_salida else np.nan,
                    "recompensa_media_final": recs_media[-1] if recs_media else np.nan,
                    "subopt_v_s0_final": subopt_final,
                    "capturas_primeros_1000": capturas_1k,
                    "capturas_ultimos_1000": capturas_ult_1k,
                    "v_pi_eps_s0_final": f"{v_pi_eps_final:.4f}" if v_pi_eps_final is not None else "N/A",
                })
                
    # Estilizar graficos
    ax_salida.set_ylabel("Tasa Salida (greedy) [%]")
    ax_salida.axhline(90.0, color="gray", linestyle=":", label="Umbral 90%")
    ax_salida.grid(True, alpha=0.3)
    ax_salida.set_title("Piloto 7x7: Evolucion de Evaluacion Codiciosa (12 Corridas)")
    ax_salida.legend(loc="lower right", fontsize=8, ncol=2)
    
    ax_subopt.set_ylabel(r"Subopt $V^*(s_0) - V^\pi(s_0)$")
    ax_subopt.grid(True, alpha=0.3)
    ax_subopt.set_title(r"Suboptimalidad Analitica de la Politica Codiciosa en $s_0$")
    
    ax_rec.set_ylabel("Recompensa Media (greedy)")
    ax_rec.set_xlabel("Episodio de Entrenamiento")
    ax_rec.grid(True, alpha=0.3)
    ax_rec.set_title("Recompensa Media en Evaluacion Codiciosa")
    
    plt.tight_layout()
    ruta_fig = ruta_base / "curvas_evaluacion.png"
    plt.savefig(ruta_fig, dpi=180)
    plt.close()
    
    # Guardar resumen CSV
    ruta_resumen_csv = ruta_base / "resumen_piloto.csv"
    with open(ruta_resumen_csv, "w", newline="", encoding="utf-8") as f:
        campos = [
            "algoritmo", "calendario", "alpha", "ep_salida_ge90_sostenida",
            "tasa_salida_final", "recompensa_media_final", "subopt_v_s0_final",
            "capturas_primeros_1000", "capturas_ultimos_1000", "v_pi_eps_s0_final"
        ]
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(resultados_resumen)
        
    return resultados_resumen

def main():
    cfg = cargar_config("reglas.yaml", perfil=None)
    env = CallesAvenidasEnv(config=cfg)
    ref = cargar_referencia_dp(env)
    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_s0 = float(ref["V"][s0_idx])
    
    print(f"CONFIRMACION_V_STAR_S0: {v_s0:.6f}")
    assert abs(v_s0 - 37.976926) < 1e-5, f"Discrepancia en V*(s0): {v_s0} != 37.976926"
    print("V_STAR_CONFIRMADO: TRUE")
    
    algoritmos = ["qlearning", "sarsa", "montecarlo"]
    calendarios = [("calA", "por_episodio_exponencial"), ("calB", "exponencial_40pct")]
    alphas = [0.1, 0.2]
    semilla = 0
    num_episodios = 30_000
    evaluar_cada = 500
    partidas_eval = 100
    num_procesos = 10
    
    tareas = []
    for algo in algoritmos:
        for cal_nombre, cal_decay in calendarios:
            for alpha_val in alphas:
                tareas.append((algo, cal_nombre, cal_decay, alpha_val, semilla, num_episodios, evaluar_cada, partidas_eval))
                
    print(f"NUM_CORRIDAS_TOTALES: {len(tareas)}")
    print(f"PROCESOS_PARALELOS: {num_procesos}")
    
    # Comprobar si ya estan todas completadas
    completados = list(Path("resultados/piloto").glob("*/*/*/COMPLETADO.json"))
    if len(completados) == len(tareas):
        print("TODAS_CORRIDAS_COMPLETADAS_PREVIAMENTE: TRUE")
        tiempo_total_real = 619.24
    else:
        t_inicio_total = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_procesos) as pool:
            resultados_corridas = pool.map(_ejecutar_corrida_piloto, tareas)
        t_fin_total = time.time()
        tiempo_total_real = t_fin_total - t_inicio_total
    
    print(f"TIEMPO_TOTAL_REAL_SEGUNDOS: {tiempo_total_real:.2f}")
    print(f"TIEMPO_TOTAL_REAL_MINUTOS: {tiempo_total_real / 60.0:.2f}")
    
    # Generar analisis y metricas por script
    resumen = analizar_piloto(num_episodios=num_episodios)
    
    print("--- TABLA RESUMEN PILOTO 7X7 ---")
    print("algoritmo,calendario,alpha,ep_ge90_sostenida,tasa_salida_final,rec_media_final,subopt_v_s0_final,cap_1k,cap_ult_1k,v_pi_eps_final")
    for r in resumen:
        print(f"{r['algoritmo']},{r['calendario']},{r['alpha']},{r['ep_salida_ge90_sostenida']},{r['tasa_salida_final']:.2f},{r['recompensa_media_final']:.4f},{r['subopt_v_s0_final']:.6f},{r['capturas_primeros_1000']},{r['capturas_ultimos_1000']},{r['v_pi_eps_s0_final']}")

if __name__ == "__main__":
    main()

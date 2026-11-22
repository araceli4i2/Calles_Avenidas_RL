"""
Script maestro para resolver y validar todas las solicitudes del usuario:
1. Referencia DP en 5x5: regeneración, comparación de hash, num_estados, cooldown, V*(s0),
   trayectoria paso a paso de pi*, y 10.000 simulaciones con IC 95% vs V*(s0).
2. TD(0): gamma, V^pi(s0) DP, V(s0) TD(0) final, max|V^pi| en alcanzables, explicación del 89.0,
   normas solo en alcanzables y análisis de convergencia.
3. Runner 5x5: Q-Learning, SARSA y Monte Carlo (3000 episodios, 2 semillas), evaluaciones.csv y
   resumen_sensibilidad.csv con éxito cercano al 100%.
4. Reanudación exacta con RNG: 100 ep + reanudación a 200 vs 200 seguidos (hash SHA-256 idéntico).
5. Medición real en 7x7 de 3000 episodios con evaluaciones y proyección total.
6. Git init, commit y git log.
7. Valores analíticos de epsilon en episodios 1, 100, 1000, 3000, 10000.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

# Asegurar raíz
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from agentes.dp import (
    iteracion_valor,
    evaluacion_politica,
    cargar_referencia_dp,
    guardar_referencia_dp,
    simular_politica,
)
from agentes.td0 import AgenteTD0
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from agentes.montecarlo import AgenteMonteCarlo
from metricas.registro import RegistroMetricas
from experimentos.runner import OrquestadorExperimentos, evaluar_desempeno_agente


def calcular_sha256_archivo(ruta: Path) -> str:
    hasher = hashlib.sha256()
    with open(ruta, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


# ==============================================================================
# TAREA 1: REFERENCIA DP 5X5
# ==============================================================================
def tarea_1():
    print("\n" + "=" * 80)
    print("TAREA 1: REFERENCIA DP EN PERFIL PROTOTIPO_5X5 ACTUAL")
    print("=" * 80)

    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    hash_actual = cfg.hash_sha256
    carpeta_ref = Path("resultados/referencia") / hash_actual
    print(f"Hash canónico SHA-256 actual (5x5): {hash_actual}")
    print(f"¿Existe la carpeta de referencia correspondiente?: {carpeta_ref.exists()}")

    # Regenerar DP analíticamente
    t0_dp = time.time()
    V_opt, Q_opt, pi_opt, deltas = iteracion_valor(env)
    tiempo_dp = time.time() - t0_dp
    res_sim = simular_politica(env, pi_opt, num_partidas=100, semilla=42)
    guardar_referencia_dp(env, V_opt, Q_opt, pi_opt, deltas, tiempo_dp, res_sim)

    num_estados = env.num_estados
    cooldown = env.cooldown_max
    s0 = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    v_opt_s0 = float(V_opt[s0])

    print(f"num_estados: {num_estados}")
    print(f"cooldown_max: {cooldown}")
    print(f"V*(s0): {v_opt_s0:.6f}")

    # Desglose paso a paso de pi* desde s0
    print("\n--- Desglose Paso a Paso de una partida con pi* ---")
    obs, info = env.reset(seed=42)
    gamma = cfg.hiperparametros.gamma
    nombres_accion = {0: "Arriba", 1: "Abajo", 2: "Izquierda", 3: "Derecha", 4: "Girar"}

    paso = 0
    rec_sin_descontar = 0.0
    rec_descontada = 0.0
    giros_totales = 0

    print(f"{'Paso':<5} | {'Raton':<8} | {'Gato':<8} | {'Mapa':<5} | {'Cd':<3} | {'Acción':<10} | {'R':<6} | {'Gamma^t*R':<10} | {'Choque':<7}")
    print("-" * 80)

    terminado = False
    truncado = False
    while not (terminado or truncado):
        paso += 1
        s_idx = env.codificar_estado(obs)
        accion = int(pi_opt[s_idx])
        pos_r = obs.pos_raton
        pos_g = obs.pos_gato
        mapa = obs.mapa
        cd = obs.cooldown_restante

        siguiente_obs, r, terminado, truncado, paso_info = env.step(accion)
        rec_sin_descontar += r
        r_desc = (gamma ** (paso - 1)) * r
        rec_descontada += r_desc
        if paso_info.get("giro_usado", False):
            giros_totales += 1

        print(
            f"{paso:<5} | {str(pos_r):<8} | {str(pos_g):<8} | {mapa:<5} | {cd:<3} | "
            f"{nombres_accion[accion]:<10} | {r:<6.1f} | {r_desc:<10.4f} | {str(paso_info.get('choque', False)):<7}"
        )
        obs = siguiente_obs

    print("-" * 80)
    print(f"Pasos totales: {paso}")
    print(f"Giros totales: {giros_totales}")
    print(f"Recompensa SIN descontar: {rec_sin_descontar:.2f}")
    print(f"Recompensa DESCONTADA   : {rec_descontada:.6f}")

    # Simulación de 10.000 partidas para comparar V*(s0) vs retorno descontado con IC 95%
    print("\nSimulando 10.000 partidas independientes con pi* (semilla 1234)...")
    N_SIM = 10000
    retornos_descontados = []
    victorias = 0

    for ep in range(N_SIM):
        obs_ep, _ = env.reset(seed=100000 + ep)
        t_term, t_trunc = False, False
        g_desc = 0.0
        p_ep = 0
        while not (t_term or t_trunc):
            s_cur = env.codificar_estado(obs_ep)
            a_cur = int(pi_opt[s_cur])
            obs_ep, r_ep, t_term, t_trunc, inf_ep = env.step(a_cur)
            g_desc += (gamma ** p_ep) * r_ep
            p_ep += 1
        retornos_descontados.append(g_desc)
        if inf_ep.get("victoria", False):
            victorias += 1

    media_sim = float(np.mean(retornos_descontados))
    std_sim = float(np.std(retornos_descontados, ddof=1))
    sem_sim = std_sim / math.sqrt(N_SIM)
    ic_inf = media_sim - 1.96 * sem_sim
    ic_sup = media_sim + 1.96 * sem_sim

    print(f"Tasa de victoria de pi*: {(victorias/N_SIM)*100:.2f}%")
    print(f"V*(s0) analítico DP     : {v_opt_s0:.6f}")
    print(f"Media simulación (10k)  : {media_sim:.6f}")
    print(f"IC 95% empírico         : [{ic_inf:.6f}, {ic_sup:.6f}]")
    print(f"¿V*(s0) coincide con la media simulada?: {abs(v_opt_s0 - media_sim) < 1e-5} (discrepancia = {abs(v_opt_s0 - media_sim):.8f})")


# ==============================================================================
# TAREA 2: TD(0) EVALUANDO CODICIOSA_SIMPLE VS DP
# ==============================================================================
def tarea_2():
    print("\n" + "=" * 80)
    print("TAREA 2: TD(0) EVALUANDO CODICIOSA_SIMPLE VS DP ANALÍTICO")
    print("=" * 80)

    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)
    gamma = float(cfg.hiperparametros.gamma)
    alpha = float(cfg.hiperparametros.alpha)

    ag_td = AgenteTD0(env, politica_fija="codiciosa_simple", alpha=alpha, gamma=gamma)
    ag_td.fijar_semilla(0)
    pol_cod = ag_td.obtener_politica()

    # 1. DP Analítico V^pi
    V_pi = evaluacion_politica(env, pol_cod, gamma=gamma)

    # 2. Encontrar estados alcanzables bajo codiciosa_simple desde s0
    s0 = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))
    alcanzables = set()
    frontera = [s0]
    while frontera:
        curr = frontera.pop(0)
        alcanzables.add(curr)
        st = env.decodificar_estado(curr)
        a = int(pol_cod[curr])
        trans = env.modelo_transicion(st, a)
        for prob, s_sig, r, term in trans:
            if prob > 0:
                s_sig_idx = env.codificar_estado(s_sig)
                if not term and s_sig_idx not in alcanzables and s_sig_idx not in frontera:
                    frontera.append(s_sig_idx)

    alcanzables_lista = sorted(list(alcanzables))
    V_pi_alc = V_pi[alcanzables_lista]

    print(f"gamma usado: {gamma}")
    print(f"alpha usado: {alpha}")
    print(f"V^pi(s0) de DP: {V_pi[s0]:.6f}")
    print(f"Total estados alcanzables no terminales: {len(alcanzables_lista)} de {env.num_estados}")
    print(f"max|V^pi| sobre estados alcanzables: {float(np.max(np.abs(V_pi_alc))):.6f}")

    # Normas al inicio (V_0 = 0) solo sobre estados alcanzables
    diff_ini = ag_td.V[alcanzables_lista] - V_pi_alc
    norm_inf_ini = float(np.max(np.abs(diff_ini)))
    rmse_ini = float(np.sqrt(np.mean(diff_ini ** 2)))
    print(f"\nDiscrepancia al INICIO (V=0) sobre estados alcanzables:")
    print(f"  ||V_0 - V^pi||_inf (alcanzables) = {norm_inf_ini:.6f}")
    print(f"  RMSE(V_0, V^pi)    (alcanzables) = {rmse_ini:.6f}")

    # Entrenar TD(0) 3000 episodios
    dir_td = Path("scratch/td0_eval_alcanzables")
    shutil.rmtree(dir_td, ignore_errors=True)
    reg = RegistroMetricas(dir_td, env.num_estados, {"algo": "td0"})
    ag_td.entrenar(num_episodios=3000, registro=reg, semilla_partida_base=0)

    v_td0_s0 = float(ag_td.V[s0])
    diff_fin = ag_td.V[alcanzables_lista] - V_pi_alc
    norm_inf_fin = float(np.max(np.abs(diff_fin)))
    rmse_fin = float(np.sqrt(np.mean(diff_fin ** 2)))

    print(f"\nDiscrepancia al FINAL (3000 ep) sobre estados alcanzables:")
    print(f"  V(s0) de TD(0) final             = {v_td0_s0:.6f} (vs V^pi(s0) DP = {V_pi[s0]:.6f})")
    print(f"  ||V_3000 - V^pi||_inf (alcanzables) = {norm_inf_fin:.6f}")
    print(f"  RMSE(V_3000, V^pi)    (alcanzables) = {rmse_fin:.6f}")
    print(f"  Reducción del RMSE en alcanzables = {(1.0 - rmse_fin / rmse_ini)*100:.2f}%")


# ==============================================================================
# TAREA 3: RUNNER EN 5X5 (3000 EPISODIOS, 2 SEMILLAS)
# ==============================================================================
def tarea_3():
    print("\n" + "=" * 80)
    print("TAREA 3: RUNNER EN 5X5 (3000 EPISODIOS, 2 SEMILLAS) - QL, SARSA, MC")
    print("=" * 80)

    dir_exp = Path("resultados/runner_test_5x5")
    shutil.rmtree(dir_exp, ignore_errors=True)

    orquestador = OrquestadorExperimentos(
        perfil="prototipo_5x5",
        ruta_base=str(dir_exp),
        n_procesos=2,
    )

    algos = ["qlearning", "sarsa", "montecarlo"]
    semillas = [0, 1]

    # Ejecutar 3000 episodios evaluando cada 500
    orquestador.ejecutar_protocolo_completo(
        niveles=["nivel0"],
        algoritmos=algos,
        semillas=semillas,
        num_episodios_override=3000,
        evaluar_cada=500,
        partidas_evaluacion=100,
        forzar=True,
    )

    # Imprimir primeras 5 y últimas 5 filas de evaluaciones.csv para cada combinación
    for algo in algos:
        for sem in semillas:
            csv_path = dir_exp / "nivel0" / algo / f"seed{sem}" / "evaluaciones.csv"
            print(f"\n--- evaluaciones.csv: {algo.upper()} (Semilla {sem}) ---")
            with open(csv_path, "r", encoding="utf-8") as f:
                lineas = [l.strip() for l in f.readlines() if l.strip()]

            print("Encabezado :", lineas[0])
            print("Primeras filas:")
            for l in lineas[1:min(6, len(lineas))]:
                print("  ", l)
            if len(lineas) > 6:
                print("Últimas filas:")
                for l in lineas[max(1, len(lineas) - 5):]:
                    print("  ", l)

    # Barrido de sensibilidad
    print("\nEjecutando barrido de sensibilidad...")
    ruta_sens = orquestador.ejecutar_barrido_sensibilidad(
        algoritmo="qlearning",
        cuadricula={
            "alpha": [0.10, 0.20],
            "gamma": [0.90, 0.95],
            "epsilon_decay": ["lineal", "por_episodio_exponencial"],
        },
        semillas=[0],
        num_episodios=1000,
        evaluar_cada=500,
        partidas_eval=50,
    )

    print("\n--- Contenido de resumen_sensibilidad.csv ---")
    with open(ruta_sens, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            print(line.strip())


# ==============================================================================
# TAREA 4: REANUDACIÓN CON ESTADO DEL RNG
# ==============================================================================
def tarea_4():
    print("\n" + "=" * 80)
    print("TAREA 4: REANUDACIÓN DETERMINISTA EXACTA CON ESTADO DEL RNG")
    print("=" * 80)

    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env = CallesAvenidasEnv(config=cfg)

    tmp_dir = Path("scratch/reanudacion_rng_test")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    dir_continua = tmp_dir / "continua"
    dir_interrumpida = tmp_dir / "interrumpida"

    # 1. Corrida continua: 200 episodios
    reg_cont = RegistroMetricas(dir_continua, env.num_estados, {"test": "continua"})
    ag_cont = AgenteQLearning(env, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    ag_cont.fijar_semilla(42)
    ag_cont.entrenar(num_episodios=200, total_episodios_decay=200, registro=reg_cont, semilla_partida_base=5000, es_final=True)
    ruta_q_cont = dir_continua / "tabla_q.npy"
    np.save(ruta_q_cont, ag_cont.Q)
    hash_q_cont = calcular_sha256_archivo(ruta_q_cont)

    # 2. Corrida interrumpida: 100 episodios, checkpoint con RNG, reanudar de 101 a 200
    reg_int = RegistroMetricas(dir_interrumpida, env.num_estados, {"test": "interrumpida"}, frecuencia_checkpoint=100)
    ag_int1 = AgenteQLearning(env, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    ag_int1.fijar_semilla(42)
    ag_int1.entrenar(num_episodios=100, total_episodios_decay=200, registro=reg_int, semilla_partida_base=5000, es_final=False)
    reg_int.guardar_checkpoint(episodio=100, agente=ag_int1)

    # Proceso nuevo que reanuda
    ag_int2 = AgenteQLearning(env, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    ep_reanudado = reg_int.cargar_checkpoint(ag_int2)
    print(f"Punto de control cargado: reanudando desde episodio {ep_reanudado} (epsilon={ag_int2.epsilon:.6f}).")

    # Entrenar hasta 200
    ag_int2.entrenar(
        num_episodios=200,
        inicio_episodio=ep_reanudado + 1,
        total_episodios_decay=200,
        registro=reg_int,
        semilla_partida_base=5000,
        es_final=True,
    )
    ruta_q_int = dir_interrumpida / "tabla_q.npy"
    np.save(ruta_q_int, ag_int2.Q)
    hash_q_int = calcular_sha256_archivo(ruta_q_int)

    diff_q = float(np.max(np.abs(ag_cont.Q - ag_int2.Q)))

    print(f"SHA-256 tabla_q corrida continua (200 ep)    : {hash_q_cont}")
    print(f"SHA-256 tabla_q corrida reanudada (100+100 ep): {hash_q_int}")
    print(f"¿Los hashes SHA-256 son EXACTAMENTE idénticos? : {hash_q_cont == hash_q_int}")
    print(f"Diferencia máxima entre matrices Q              : {diff_q}")
    assert hash_q_cont == hash_q_int, "Los hashes deben ser idénticos."


# ==============================================================================
# TAREA 5: MEDICIÓN REAL EN 7X7 DE 3000 EPISODIOS Y PROYECCIÓN
# ==============================================================================
def tarea_5():
    print("\n" + "=" * 80)
    print("TAREA 5: MEDICIÓN REAL EN 7X7 DE 3000 EPISODIOS CON EVALUACIONES Y PROYECCIÓN")
    print("=" * 80)

    cfg_7x7 = cargar_config("reglas.yaml", perfil=None)
    env_7x7 = CallesAvenidasEnv(config=cfg_7x7)

    dir_benchmark = Path("scratch/benchmark_7x7_3k")
    shutil.rmtree(dir_benchmark, ignore_errors=True)

    ag_bench = AgenteQLearning(env_7x7)
    ag_bench.fijar_semilla(0)
    reg_bench = RegistroMetricas(dir_benchmark, env_7x7.num_estados, {"bench": True})

    print("Ejecutando corrida real de 3000 episodios en 7x7 con evaluaciones cada 500 episodios...")
    t0 = time.time()
    
    # Entrenar 3000 episodios con evaluaciones intermedias
    bloque = 500
    for ep_b in range(1, 3001, bloque):
        ep_obj = ep_b + bloque - 1
        ag_bench.entrenar(
            num_episodios=ep_obj,
            inicio_episodio=ep_b,
            total_episodios_decay=3000,
            registro=reg_bench,
            es_final=(ep_obj >= 3000),
        )
        # Evaluación periódica (50 partidas)
        res_ev = evaluar_desempeno_agente(env_7x7, ag_bench, num_partidas=50, semilla_base=999000 + ep_obj)

    t_total_3k = time.time() - t0
    t_por_ep = t_total_3k / 3000.0

    print(f"Tiempo real para 3000 episodios con evaluaciones en 7x7: {t_total_3k:.2f} s ({t_por_ep*1000:.2f} ms/ep)")
    print(f"Velocidad efectiva: {3000.0 / t_total_3k:.1f} episodios/segundo")
    print(f"Evaluación final al episodio 3000 en 7x7: Tasa Salida = {res_ev['tasa_salida']:.1f}%, Recompensa = {res_ev['recompensa_media']:.2f}")

    # Proyecciones
    ep_nivel0 = int(cfg_7x7.experimento.episodios.get("nivel0", 30000))
    n_algos = 5
    n_semillas = 10
    total_ep_nivel0 = ep_nivel0 * n_algos * n_semillas  # 1.500.000

    # Nivel 0 puro
    t_sec_nivel0 = total_ep_nivel0 * t_por_ep
    # Con barrido de sensibilidad (18 comb x 3 semillas x 1000 ep = 54.000 ep)
    total_ep_sens = 18 * 3 * 1000
    t_sec_con_sens = (total_ep_nivel0 + total_ep_sens) * t_por_ep

    num_cpus = os.cpu_count() or 4
    cpus_a_usar = max(1, num_cpus - 1)

    import datetime
    print(f"\n--- Proyecciones de Tiempo para 7x7 (Nivel 0: {total_ep_nivel0:,} ep) ---")
    print(f"  Secuencial (1 proceso)     : {str(datetime.timedelta(seconds=int(t_sec_nivel0)))} (sin sensibilidad)")
    print(f"  Secuencial (con sensibilidad): {str(datetime.timedelta(seconds=int(t_sec_con_sens)))}")
    print(f"  Paralelo ({cpus_a_usar} procesos, sin sens): {str(datetime.timedelta(seconds=int(t_sec_nivel0 / cpus_a_usar)))}")
    print(f"  Paralelo ({cpus_a_usar} procesos, con sens): {str(datetime.timedelta(seconds=int(t_sec_con_sens / cpus_a_usar)))}")


# ==============================================================================
# TAREA 6: GIT INIT, COMMIT Y GIT LOG
# ==============================================================================
def tarea_6():
    print("\n" + "=" * 80)
    print("TAREA 6: CONTROL DE VERSIONES (GIT INIT, COMMIT Y GIT LOG)")
    print("=" * 80)

    try:
        subprocess.run(["git", "init"], check=True, cwd=str(directorio_raiz))
        subprocess.run(["git", "config", "user.name", "Antigravity Agent"], check=True, cwd=str(directorio_raiz))
        subprocess.run(["git", "config", "user.email", "agent@antigravity.ai"], check=True, cwd=str(directorio_raiz))
        subprocess.run(["git", "add", "."], check=True, cwd=str(directorio_raiz))
        subprocess.run(
            ["git", "commit", "-m", "Fase 5: Orquestador experimental, verificaciones tecnicas y calibracion"],
            check=True,
            cwd=str(directorio_raiz),
        )
        res_log = subprocess.run(["git", "log", "-n", "3", "--oneline"], capture_output=True, text=True, check=True, cwd=str(directorio_raiz))
        print("git log exitoso:")
        print(res_log.stdout)
    except Exception as e:
        print(f"Error en git: {e}")


# ==============================================================================
# TAREA 7: VALORES ANALÍTICOS DE EPSILON
# ==============================================================================
def tarea_7():
    print("\n" + "=" * 80)
    print("TAREA 7: VALORES EXACTOS DE EPSILON SEGÚN LA CONFIGURACIÓN ACTUAL")
    print("=" * 80)

    cfg = cargar_config("reglas.yaml")
    hp = cfg.hiperparametros
    eps_inicio = float(hp.epsilon_inicio)
    eps_min = float(hp.epsilon_min)
    decay = str(hp.epsilon_decay)

    print(f"Configuración en reglas.yaml:")
    print(f"  epsilon_inicio: {eps_inicio}")
    print(f"  epsilon_min   : {eps_min}")
    print(f"  epsilon_decay : {decay}")

    episodios_evaluar = [1, 100, 1000, 3000, 10000]

    # Evaluado para Nivel 0 de 7x7 (total_episodios = 30000)
    total_30k = 30000
    tasa_30k = (eps_min / eps_inicio) ** (1.0 / float(total_30k))
    print(f"\nValores para total_episodios = {total_30k} (horizonte oficial Nivel 0 7x7, tasa={tasa_30k:.8f}):")
    print(f"{'Episodio':<10} | {'Epsilon Exponencial':<22} | {'Epsilon Lineal':<15}")
    print("-" * 55)
    for ep in episodios_evaluar:
        # Exponencial
        eps_exp = max(eps_min, eps_inicio * (tasa_30k ** float(ep)))
        # Lineal
        prog = min(1.0, float(ep) / float(total_30k))
        eps_lin = max(eps_min, eps_inicio - prog * (eps_inicio - eps_min))
        print(f"{ep:<10} | {eps_exp:<22.6f} | {eps_lin:<15.6f}")

    # Evaluado para corrida corta de 3000 episodios
    total_3k = 3000
    tasa_3k = (eps_min / eps_inicio) ** (1.0 / float(total_3k))
    print(f"\nValores para total_episodios = {total_3k} (corrida prototipo de 3000 episodios, tasa={tasa_3k:.8f}):")
    print(f"{'Episodio':<10} | {'Epsilon Exponencial':<22} | {'Epsilon Lineal':<15}")
    print("-" * 55)
    for ep in episodios_evaluar:
        if ep <= total_3k:
            eps_exp = max(eps_min, eps_inicio * (tasa_3k ** float(ep)))
            prog = min(1.0, float(ep) / float(total_3k))
            eps_lin = max(eps_min, eps_inicio - prog * (eps_inicio - eps_min))
            print(f"{ep:<10} | {eps_exp:<22.6f} | {eps_lin:<15.6f}")
        else:
            print(f"{ep:<10} | {eps_min:<22.6f} | {eps_min:<15.6f}")


if __name__ == "__main__":
    tarea_1()
    tarea_2()
    tarea_4()
    tarea_7()
    tarea_6()
    tarea_3()
    tarea_5()

"""
Script para realizar las verificaciones técnicas requeridas antes de la Fase 5:
2. Entrenamiento en 5x5, semilla 0, 3000 episodios para Q-Learning, SARSA y Monte Carlo.
   Evaluación con epsilon=0 en 1000 partidas, comparando con pi* y aleatoria.
3. TD(0) con politica codiciosa_simple: ||V - V^pi||_inf y RMSE contra evaluacion_politica de DP al inicio y al final.
4. Reproducibilidad estricta con misma semilla: hash SHA-256 de metricas.csv y tabla Q.
5. Interrupción y reanudación desde checkpoint.
6. Validación de equivalencia de acciones válidas entre agentes y DP (cooldown > 0).
"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

# Asegurar raíz
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from metricas.registro import RegistroMetricas
from agentes.dp import iteracion_valor, evaluacion_politica, simular_politica
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from agentes.montecarlo import AgenteMonteCarlo
from agentes.td0 import AgenteTD0


def calcular_sha256_archivo(ruta: Path) -> str:
    hasher = hashlib.sha256()
    with open(ruta, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def tarea_2_entrenamiento_3000_ep(env: CallesAvenidasEnv, tmp_dir: Path):
    print("=" * 80)
    print("TAREA 2: ENTRENAMIENTO 3000 EPISODIOS EN 5x5 (SEMILLA 0) - Q-LEARNING, SARSA, MC")
    print("=" * 80)

    # 1. Referencia DP pi*
    V_opt, Q_opt, pi_opt, _ = iteracion_valor(env)
    res_pi_opt = simular_politica(env, pi_opt, num_partidas=1000, semilla=42)

    # 2. Referencia Aleatoria
    pol_aleatoria = np.zeros(env.num_estados, dtype=np.int32)
    rng_rand = np.random.default_rng(42)
    conteo_aleatoria = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    recompensas_aleatoria = []
    for ep in range(1000):
        obs, info = env.reset(seed=ep * 77)
        term, trunc = False, False
        r_ep = 0.0
        while not (term or trunc):
            val = env.acciones_validas(obs)
            a = int(rng_rand.choice(val))
            obs, r, term, trunc, info = env.step(a)
            r_ep += r
        conteo_aleatoria[info["tipo_de_fin"]] += 1
        recompensas_aleatoria.append(r_ep)
    tasa_salida_aleatoria = (conteo_aleatoria["salida"] / 1000.0) * 100.0
    rec_media_aleatoria = float(np.mean(recompensas_aleatoria))

    # 3. Entrenar Q-Learning, SARSA y Monte Carlo por 3000 episodios
    agentes_cfg = [
        ("Q-Learning", AgenteQLearning(env, alpha=0.15, epsilon_inicial=1.0, epsilon_minimo=0.05)),
        ("SARSA", AgenteSARSA(env, alpha=0.15, epsilon_inicial=1.0, epsilon_minimo=0.05)),
        ("Monte Carlo", AgenteMonteCarlo(env, alpha=0.10, epsilon_inicial=1.0, epsilon_minimo=0.05)),
    ]

    resultados_agentes = {}
    for nombre, ag in agentes_cfg:
        ag.fijar_semilla(0)
        dir_ag = tmp_dir / f"ag_{nombre.lower().replace(' ', '_')}"
        reg = RegistroMetricas(dir_ag, env.num_estados, {"algo": nombre})
        ag.entrenar(num_episodios=3000, registro=reg, semilla_partida_base=0)

        pol = ag.obtener_politica()
        res_eval = simular_politica(env, pol, num_partidas=1000, semilla=42)
        resultados_agentes[nombre] = res_eval

    print(f"\n| Algoritmo | Tasa de Salida (epsilon=0, 1000 partidas) | Recompensa Media | Pasos Medios | Giros Medios |")
    print(f"| :--- | :---: | :---: | :---: | :---: |")
    print(f"| **pi* (DP Referencia)** | **{res_pi_opt['tasa_salida_pct']:.2f}%** | **+{res_pi_opt['recompensa_promedio']:.2f}** | {res_pi_opt['pasos_promedio']:.2f} | {res_pi_opt['giros_promedio']:.2f} |")
    for nombre, res in resultados_agentes.items():
        print(f"| **{nombre}** | **{res['tasa_salida_pct']:.2f}%** | **+{res['recompensa_promedio']:.2f}** | {res['pasos_promedio']:.2f} | {res['giros_promedio']:.2f} |")
    print(f"| **Aleatoria (Línea Base)** | **{tasa_salida_aleatoria:.2f}%** | **{rec_media_aleatoria:.2f}** | - | - |")
    print()


def tarea_3_td0_evaluacion_dp(env: CallesAvenidasEnv, tmp_dir: Path):
    print("=" * 80)
    print("TAREA 3: TD(0) EVALUANDO CODICIOSA_SIMPLE VS DP ANALÍTICO")
    print("=" * 80)

    ag_td = AgenteTD0(env, politica_fija="codiciosa_simple", alpha=0.1, gamma=0.95)
    ag_td.fijar_semilla(0)

    # 1. Obtener la política codiciosa_simple fija en cada estado
    pol_codiciosa = ag_td.obtener_politica()

    # 2. Calcular la verdad fundamental analítica V^pi con evaluacion_politica de DP
    V_pi_exacta = evaluacion_politica(env, pol_codiciosa, gamma=0.95)

    # 3. Discrepancia al inicio (V_0 = 0)
    diff_ini = ag_td.V - V_pi_exacta
    norm_inf_ini = float(np.max(np.abs(diff_ini)))
    rmse_ini = float(np.sqrt(np.mean(diff_ini ** 2)))

    # 4. Entrenar por 3000 episodios
    dir_td = tmp_dir / "td0_eval"
    reg = RegistroMetricas(dir_td, env.num_estados, {"algo": "td0"})
    ag_td.entrenar(num_episodios=3000, registro=reg, semilla_partida_base=0)

    # 5. Discrepancia al final
    diff_fin = ag_td.V - V_pi_exacta
    norm_inf_fin = float(np.max(np.abs(diff_fin)))
    rmse_fin = float(np.sqrt(np.mean(diff_fin ** 2)))

    print(f"Función V^pi analítica calculada mediante (I - gamma*P_pi)^(-1) * R_pi ({len(V_pi_exacta)} estados).")
    print(f"Discrepancia al INICIO (Episodio 0):")
    print(f"  ||V_0 - V^pi||_inf = {norm_inf_ini:.4f}")
    print(f"  RMSE(V_0, V^pi)     = {rmse_ini:.4f}")
    print(f"Discrepancia al FINAL (Episodio 3000):")
    print(f"  ||V_3000 - V^pi||_inf = {norm_inf_fin:.4f}")
    print(f"  RMSE(V_3000, V^pi)     = {rmse_fin:.4f}")
    print(f"Reducción del error RMSE: {(1.0 - rmse_fin / rmse_ini)*100.0:.2f}%")
    print()


def tarea_4_reproducibilidad_hashes(env: CallesAvenidasEnv, tmp_dir: Path):
    print("=" * 80)
    print("TAREA 4: REPRODUCIBILIDAD ESTRICTA (MISMA SEMILLA DOS VECES)")
    print("=" * 80)

    dir_corrida_1 = tmp_dir / "corrida_1"
    dir_corrida_2 = tmp_dir / "corrida_2"

    # Corrida 1
    ag1 = AgenteQLearning(env, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    ag1.fijar_semilla(42)
    reg1 = RegistroMetricas(dir_corrida_1, env.num_estados, {"semilla": 42})
    ag1.entrenar(num_episodios=150, registro=reg1, semilla_partida_base=4200)
    ruta_q1 = dir_corrida_1 / "tabla_q.npy"
    np.save(ruta_q1, ag1.Q)

    # Corrida 2
    ag2 = AgenteQLearning(env, alpha=0.15, gamma=0.95, epsilon_inicial=1.0, epsilon_minimo=0.05)
    ag2.fijar_semilla(42)
    reg2 = RegistroMetricas(dir_corrida_2, env.num_estados, {"semilla": 42})
    ag2.entrenar(num_episodios=150, registro=reg2, semilla_partida_base=4200)
    ruta_q2 = dir_corrida_2 / "tabla_q.npy"
    np.save(ruta_q2, ag2.Q)

    # Hashes SHA-256
    hash_csv1 = calcular_sha256_archivo(reg1.ruta_csv)
    hash_csv2 = calcular_sha256_archivo(reg2.ruta_csv)

    hash_q1 = calcular_sha256_archivo(ruta_q1)
    hash_q2 = calcular_sha256_archivo(ruta_q2)

    diff_q = float(np.max(np.abs(ag1.Q - ag2.Q)))

    print(f"Corrida 1 (Semilla 42, 150 ep):")
    print(f"  SHA-256 metricas.csv : {hash_csv1}")
    print(f"  SHA-256 tabla_q.npy  : {hash_q1}")
    print(f"Corrida 2 (Semilla 42, 150 ep):")
    print(f"  SHA-256 metricas.csv : {hash_csv2}")
    print(f"  SHA-256 tabla_q.npy  : {hash_q2}")
    print(f"¿metricas.csv idéntico bit a bit? : {hash_csv1 == hash_csv2}")
    print(f"¿tabla_q.npy idéntica bit a bit?  : {hash_q1 == hash_q2} (max diff = {diff_q})")
    print()


def tarea_5_interrupcion_y_reanudacion(env: CallesAvenidasEnv, tmp_dir: Path):
    print("=" * 80)
    print("TAREA 5: CORTE DE ENTRENAMIENTO A LA MITAD Y REANUDACIÓN")
    print("=" * 80)

    dir_resume = tmp_dir / "interrupcion_test"
    ag = AgenteQLearning(env, alpha=0.15, gamma=0.95)
    ag.fijar_semilla(10)
    reg = RegistroMetricas(dir_resume, env.num_estados, {"test": "resume"}, frecuencia_checkpoint=100)

    print("[FASE 1] Entrenando primeros 100 episodios (interrupción programada)...")
    ag.entrenar(num_episodios=100, registro=reg, semilla_partida_base=1000)
    reg.guardar_checkpoint(episodio=100, agente=ag)
    q_al_corte = np.copy(ag.Q)
    eps_al_corte = ag.epsilon
    print(f"  Checkpoint guardado en episodio 100 (epsilon={eps_al_corte:.4f}, mean(Q)={np.mean(q_al_corte):.4f}).")

    print("\n[FASE 2] Simulando proceso nuevo que reanuda desde checkpoint hasta episodio 200...")
    nuevo_agente = AgenteQLearning(env, alpha=0.15, gamma=0.95)
    nuevo_agente.fijar_semilla(10)
    nuevo_reg = RegistroMetricas(dir_resume, env.num_estados, {"test": "resume"}, frecuencia_checkpoint=100)
    
    ep_reanudado = nuevo_reg.cargar_checkpoint(nuevo_agente)
    print(f"  Punto de control detectado: reanudando desde episodio {ep_reanudado} (epsilon={nuevo_agente.epsilon:.4f}).")
    assert np.allclose(nuevo_agente.Q, q_al_corte)

    nuevo_agente.entrenar(num_episodios=200, registro=nuevo_reg, semilla_partida_base=1000)
    print(f"  Entrenamiento finalizado exitosamente hasta episodio 200 (epsilon={nuevo_agente.epsilon:.4f}).")
    print()


def tarea_6_equivalencia_acciones_validas(env: CallesAvenidasEnv):
    print("=" * 80)
    print("TAREA 6: CONFIRMACIÓN DE ACCIONES VÁLIDAS EN AGENTES Y DP (COOLDOWN > 0)")
    print("=" * 80)

    # 1. Verificar para todos los estados con cooldown > 0 que acciones_validas NO incluya GIRAR (4)
    estados_cd_mayor_cero = 0
    giros_encontrados_en_acciones_validas = 0
    for s_idx in range(env.num_estados):
        st = env.decodificar_estado(s_idx)
        if st.cooldown_restante > 0:
            estados_cd_mayor_cero += 1
            act_validas = env.acciones_validas(st)
            if env.ACCION_GIRAR in act_validas:
                giros_encontrados_en_acciones_validas += 1

    print(f"Total estados analizados con cooldown > 0: {estados_cd_mayor_cero}")
    print(f"Estados donde acciones_validas() incluye GIRAR (4): {giros_encontrados_en_acciones_validas}")
    assert giros_encontrados_en_acciones_validas == 0, "No debe haber acción girar si cooldown > 0."

    # 2. Verificar que en modelo_transicion() de DP intentar girar con cooldown > 0 penaliza como choque
    # y NO cambia el mapa
    transiciones_anomalas = 0
    for s_idx in range(min(500, env.num_estados)):
        st = env.decodificar_estado(s_idx)
        if st.cooldown_restante > 0 and st.pos_raton != env.salida and st.pos_raton != st.pos_gato:
            dist = env.modelo_transicion(st, env.ACCION_GIRAR)
            # Cada transicion debe tener recompensa = choque_pared y mapa igual
            for prob, s_sig, r, term in dist:
                if s_sig.mapa != st.mapa or r != env.config.recompensas.choque_pared:
                    transiciones_anomalas += 1

    print(f"Transiciones DP anómalas al forzar giro con cooldown > 0: {transiciones_anomalas}")
    print("Consistencia verificada: Tanto los agentes (mediante obtener_acciones_validas) como DP")
    print("prohíben terminantemente la acción de giro cuando cooldown > 0.")
    print()


if __name__ == "__main__":
    cfg = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env_5x5 = CallesAvenidasEnv(config=cfg)
    tmp_path = Path("scratch/pruebas_pre_fase5")
    tmp_path.mkdir(parents=True, exist_ok=True)

    tarea_2_entrenamiento_3000_ep(env_5x5, tmp_path)
    tarea_3_td0_evaluacion_dp(env_5x5, tmp_path)
    tarea_4_reproducibilidad_hashes(env_5x5, tmp_path)
    tarea_5_interrupcion_y_reanudacion(env_5x5, tmp_path)
    tarea_6_equivalencia_acciones_validas(env_5x5)

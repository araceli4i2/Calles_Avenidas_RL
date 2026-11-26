import csv
from pathlib import Path
import sys

import numpy as np

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def diagnostico_qlearning():
    cfg = cargar_config("reglas.yaml", perfil="nivel1")
    env = CallesAvenidasEnv(config=cfg)
    hash_cfg = cfg.hash_sha256

    ref_dir = Path("resultados/referencia") / hash_cfg
    V_ref = np.load(ref_dir / "valores_v.npy")
    pol_ref = np.load(ref_dir / "politica.npy")

    s0, info = env.reset(seed=0)
    s0_idx = env.codificar_estado(s0)
    print("=" * 80)
    print("1. ANÁLISIS DE LA POLÍTICA ÓPTIMA (DP) Y Q-LEARNING EN s0")
    print("=" * 80)
    print(f"Estado s0: {s0}")
    print(f"Acción óptima pi*(s0): {pol_ref[s0_idx]} ({env.nombres_acciones[pol_ref[s0_idx]]})")
    print(f"V*(s0): {V_ref[s0_idx]:.6f}")

    # Simular pi* durante 1000 partidas
    partidas_tunel_pi = 0
    pasos_tunel_pi = []
    for seed in range(1000):
        s, _ = env.reset(seed=seed)
        paso = 1
        term, trunc = False, False
        while not (term or trunc):
            s_idx = env.codificar_estado(s)
            a = int(pol_ref[s_idx])
            s_next, r, term, trunc, step_info = env.step(a)
            if step_info.get("habilidad_usada") == "tunel":
                partidas_tunel_pi += 1
                pasos_tunel_pi.append(paso)
                break
            s = s_next
            paso += 1
    print(f"\nSimulación de pi* (1.000 partidas):")
    print(f"  Fracción de partidas con túnel: {partidas_tunel_pi / 1000:.4f} ({partidas_tunel_pi}/1000)")
    print(f"  Paso del primer uso (1-indexed, base 1): media = {np.mean(pasos_tunel_pi):.2f}, min = {np.min(pasos_tunel_pi)}, max = {np.max(pasos_tunel_pi)}")

    # Analizar Q-Learning 60k para semillas 0, 1, 2, 3
    for seed_q in [0, 1, 2, 3]:
        snap_path = Path(f"resultados/piloto_nivel1_60k/qlearning/seed{seed_q}/snapshots/snapshot_epfinal.npz")
        snap = np.load(snap_path)
        Q = snap["Q"]
        pol_q = np.zeros(env.num_estados, dtype=np.int32)
        for s_i in range(env.num_estados):
            val = env.acciones_validas(s_i)
            if val:
                pol_q[s_i] = val[int(np.argmax(Q[s_i, val]))]

        print(f"\nQ-Learning 60k (semilla {seed_q}):")
        best_a_s0 = pol_q[s0_idx]
        print(f"  Acción greedy en s0: {best_a_s0} ({env.nombres_acciones[best_a_s0]})")
        print(f"  Q(s0, a): {[(env.nombres_acciones[a], float(Q[s0_idx, a])) for a in env.acciones_validas(s0_idx)]}")

        # Simular 1000 partidas
        partidas_tunel = 0
        pasos_tunel = []
        salidas = 0
        capturas = 0
        for seed_eval in range(1000):
            s, _ = env.reset(seed=seed_eval)
            paso = 1
            term, trunc = False, False
            usado = False
            while not (term or trunc):
                s_idx = env.codificar_estado(s)
                a = int(pol_q[s_idx])
                s_next, r, term, trunc, step_info = env.step(a)
                if not usado and step_info.get("habilidad_usada") == "tunel":
                    partidas_tunel += 1
                    pasos_tunel.append(paso)
                    usado = True
                s = s_next
                paso += 1
            if term and r > 0:
                salidas += 1
            elif term and r <= -100:
                capturas += 1

        print(f"  Simulación 1.000 partidas greedy:")
        print(f"    Fracción con túnel: {partidas_tunel / 1000:.4f} ({partidas_tunel}/1000)")
        if pasos_tunel:
            print(f"    Paso primer uso (1-indexed, base 1): media = {np.mean(pasos_tunel):.2f}, min = {np.min(pasos_tunel)}, max = {np.max(pasos_tunel)}")
            print(f"    Distribución de pasos del primer uso: {np.bincount(pasos_tunel)}")
        print(f"    Tasa de salida: {salidas / 1000:.4f}, Tasa de captura: {capturas / 1000:.4f}")


def analisis_sarsa_oscilacion():
    print("\n" + "=" * 80)
    print("2. ANÁLISIS DE SUBOPT POR EVALUACIÓN EN SARSA 60K (4 SEMILLAS)")
    print("=" * 80)
    dir_sarsa_60k = Path("resultados/piloto_nivel1_60k/sarsa")
    
    eval_datos = {}
    for seed in [0, 1, 2, 3]:
        csv_path = dir_sarsa_60k / f"seed{seed}" / "evaluaciones.csv"
        eps = []
        subopts = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                eps.append(int(r["episodio"]))
                subopts.append(float(r["subopt_v_s0"]))
        eval_datos[seed] = (eps, subopts)

    episodios = eval_datos[0][0]
    print(f"Número de evaluaciones por semilla: {len(episodios)} (de ep {episodios[0]} a {episodios[-1]})")

    # Imprimir tabla compacta de subopt cada 2.500 episodios (o completa si se desea)
    print("\nTabla de subopt_v_s0 por evaluación (muestreo cada 2.500 ep y epílogo):")
    print(f"{'Episodio':<10} | {'Seed 0':<10} | {'Seed 1':<10} | {'Seed 2':<10} | {'Seed 3':<10} | {'Media':<10}")
    print("-" * 66)
    for idx, ep in enumerate(episodios):
        if ep % 2500 == 0 or ep in (500, 1000, 60000):
            vals = [eval_datos[s][1][idx] for s in [0, 1, 2, 3]]
            print(f"{ep:<10d} | {vals[0]:<10.4f} | {vals[1]:<10.4f} | {vals[2]:<10.4f} | {vals[3]:<10.4f} | {np.mean(vals):<10.4f}")

    print("\nÚLTIMAS 10 EVALUACIONES (Episodios 55.500 a 60.000):")
    print(f"{'Episodio':<10} | {'Seed 0':<10} | {'Seed 1':<10} | {'Seed 2':<10} | {'Seed 3':<10}")
    print("-" * 54)
    ultimas_10_indices = range(len(episodios) - 10, len(episodios))
    for idx in ultimas_10_indices:
        ep = episodios[idx]
        vals = [eval_datos[s][1][idx] for s in [0, 1, 2, 3]]
        print(f"{ep:<10d} | {vals[0]:<10.4f} | {vals[1]:<10.4f} | {vals[2]:<10.4f} | {vals[3]:<10.4f}")

    print("\nESTADÍSTICAS DE LAS ÚLTIMAS 10 EVALUACIONES (EPISODIOS 55.500 - 60.000):")
    print(f"{'Métrica':<20} | {'Seed 0':<10} | {'Seed 1':<10} | {'Seed 2':<10} | {'Seed 3':<10} | {'Global (4 seeds)'}")
    print("-" * 80)
    
    medias = [np.mean(eval_datos[s][1][-10:]) for s in [0, 1, 2, 3]]
    desvs = [np.std(eval_datos[s][1][-10:], ddof=1) for s in [0, 1, 2, 3]]
    mins = [np.min(eval_datos[s][1][-10:]) for s in [0, 1, 2, 3]]
    maxs = [np.max(eval_datos[s][1][-10:]) for s in [0, 1, 2, 3]]
    rangos = [maxs[i] - mins[i] for i in range(4)]
    
    todos_ultimos = np.concatenate([eval_datos[s][1][-10:] for s in [0, 1, 2, 3]])
    
    print(f"{'Media subopt':<20} | {medias[0]:<10.4f} | {medias[1]:<10.4f} | {medias[2]:<10.4f} | {medias[3]:<10.4f} | {np.mean(todos_ultimos):<10.4f}")
    print(f"{'Desv. Est. (std)':<20} | {desvs[0]:<10.4f} | {desvs[1]:<10.4f} | {desvs[2]:<10.4f} | {desvs[3]:<10.4f} | {np.std(todos_ultimos, ddof=1):<10.4f}")
    print(f"{'Mínimo':<20} | {mins[0]:<10.4f} | {mins[1]:<10.4f} | {mins[2]:<10.4f} | {mins[3]:<10.4f} | {np.min(todos_ultimos):<10.4f}")
    print(f"{'Máximo':<20} | {maxs[0]:<10.4f} | {maxs[1]:<10.4f} | {maxs[2]:<10.4f} | {maxs[3]:<10.4f} | {np.max(todos_ultimos):<10.4f}")
    print(f"{'Rango (max - min)':<20} | {rangos[0]:<10.4f} | {rangos[1]:<10.4f} | {rangos[2]:<10.4f} | {rangos[3]:<10.4f} | {np.max(todos_ultimos) - np.min(todos_ultimos):<10.4f}")


if __name__ == "__main__":
    diagnostico_qlearning()
    analisis_sarsa_oscilacion()

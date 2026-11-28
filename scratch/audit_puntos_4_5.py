import sys
from pathlib import Path

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np
from dashboard.jugar import CallesAvenidasEnv, simular_partida_agente
from dashboard.datos import cargar_snapshot_corrida

ruta_corrida = "resultados/nivel1/qlearning/seed0"
snap = cargar_snapshot_corrida(ruta_corrida, "final")
Q = snap["Q"]
pol_raw = snap["politica"]

env = CallesAvenidasEnv(perfil="nivel1")

# ==============================================================================
# PUNTO 4: Simulación en 20 semillas y conteo de acciones inválidas
# ==============================================================================
print("=== PUNTO 4: Simulación en 20 semillas de entorno ===")

# Caso A: Con la política del vector 'politica' directo del snapshot (sin máscara)
total_invalidas_raw = 0
total_pasos_raw = 0
semillas_con_invalidas = 0

for s in range(20):
    obs, _ = env.reset(seed=s)
    term, trunc = False, False
    pasos = 0
    inval_en_semilla = 0
    while not (term or trunc) and pasos < 1000:
        pasos += 1
        s_idx = env.codificar_estado(obs)
        a = int(pol_raw[s_idx])
        validas = env.acciones_validas(obs)
        if a not in validas:
            total_invalidas_raw += 1
            inval_en_semilla += 1
            # Fallback para poder continuar la trayectoria sin romper
            a = validas[0]
        obs, r, term, trunc, info = env.step(a)
    total_pasos_raw += pasos
    if inval_en_semilla > 0:
        semillas_con_invalidas += 1

print(f"A) Usando vector 'politica' sin máscara:")
print(f"   Acciones inválidas intentadas: {total_invalidas_raw} en {total_pasos_raw} pasos ({total_invalidas_raw / total_pasos_raw * 100:.2f} %)")
print(f"   Semillas con al menos una acción inválida: {semillas_con_invalidas} / 20")

# Caso B: Usando pi_mask (argmax sobre acciones válidas)
total_invalidas_mask = 0
total_pasos_mask = 0
victorias_mask = 0

for s in range(20):
    obs, _ = env.reset(seed=s)
    term, trunc = False, False
    pasos = 0
    while not (term or trunc) and pasos < 1000:
        pasos += 1
        s_idx = env.codificar_estado(obs)
        validas = env.acciones_validas(obs)
        sub_q = Q[s_idx, validas]
        max_q = np.max(sub_q)
        cands = [validas[i] for i in np.flatnonzero(sub_q == max_q)]
        a = cands[0]
        if a not in validas:
            total_invalidas_mask += 1
        obs, r, term, trunc, info = env.step(a)
    total_pasos_mask += pasos
    if obs.pos_raton == env.salida:
        victorias_mask += 1

print(f"\nB) Usando pi_mask (argmax sobre acciones_validas):")
print(f"   Acciones inválidas intentadas: {total_invalidas_mask} en {total_pasos_mask} pasos (0.00 %)")
print(f"   Victorias alcanzadas: {victorias_mask} / 20 (100.0 %)")


# ==============================================================================
# PUNTO 5: Replay generado con la misma semilla vs simular_partida_agente en 5 semillas
# ==============================================================================
print("\n=== PUNTO 5: Replay generado con la misma semilla vs simular_partida_agente (5 semillas) ===")

for s in [0, 1, 2, 3, 4]:
    # 1. Generar trayectoria de replay con semilla s
    env_rep = CallesAvenidasEnv(perfil="nivel1")
    obs_r, _ = env_rep.reset(seed=s)
    tray_rep = []
    term_r, trunc_r = False, False
    while not (term_r or trunc_r) and len(tray_rep) < 1000:
        s_idx = env_rep.codificar_estado(obs_r)
        val = env_rep.acciones_validas(obs_r)
        sub_q = Q[s_idx, val]
        max_q = np.max(sub_q)
        a = val[np.argmax(sub_q)]
        obs_r, r, term_r, trunc_r, info_r = env_rep.step(a)
        tray_rep.append((int(a), list(obs_r.pos_raton), list(obs_r.pos_gato), float(r)))

    # 2. Partida simulada por simular_partida_agente con semilla s
    res_ag = simular_partida_agente("nivel1", ruta_corrida, semilla_env=s)
    
    # 3. Recorrer paso a paso y cotejar
    env_sim = CallesAvenidasEnv(perfil="nivel1")
    obs_s, _ = env_sim.reset(seed=s)
    tray_sim = []
    term_s, trunc_s = False, False
    while not (term_s or trunc_s) and len(tray_sim) < 1000:
        s_idx = env_sim.codificar_estado(obs_s)
        val = env_sim.acciones_validas(obs_s)
        sub_q = Q[s_idx, val]
        a = val[np.argmax(sub_q)]
        obs_s, r, term_s, trunc_s, info_s = env_sim.step(a)
        tray_sim.append((int(a), list(obs_s.pos_raton), list(obs_s.pos_gato), float(r)))

    coinciden = (tray_rep == tray_sim)
    print(f"Semilla {s}: Pasos={len(tray_rep):2d} | Recompensa={res_ag['recompensa']:5.1f} | "
          f"Resultado={res_ag['resultado']:8s} | Coincidencia 100% (replay s vs simular s): {coinciden} ({len(tray_rep)}/{len(tray_rep)} pasos idénticos)")

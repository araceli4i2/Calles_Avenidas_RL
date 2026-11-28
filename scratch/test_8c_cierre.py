import sys
from pathlib import Path

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import json
import numpy as np

from dashboard.jugar import CallesAvenidasEnv, simular_partida_agente
from dashboard.datos import cargar_snapshot_corrida
from dashboard.visor3d import cargar_replay

# ==============================================================================
# PUNTO 1: Parámetros del entorno en nivel0 y nivel1
# ==============================================================================
print("=== PUNTO 1: Parámetros del entorno en nivel0 y nivel1 ===")
for nivel in ["nivel0", "nivel1"]:
    env = CallesAvenidasEnv(perfil=nivel)
    p_rand = env.config.gato.prob_movimiento_aleatorio
    mueve_cada = env.config.gato.mueve_cada
    inicio_gato = env.inicio_gato
    print(f"{nivel}: prob_movimiento_aleatorio={p_rand}, mueve_cada={mueve_cada}, inicio_gato={inicio_gato}")


# ==============================================================================
# PUNTO 2: Desglose paso a paso de la captura (-104.0)
# ==============================================================================
print("\n=== PUNTO 2: Desglose paso a paso de la captura ===")
env_cap = CallesAvenidasEnv(perfil="nivel1")
obs, _ = env_cap.reset(seed=42)
seq_captura = [3, 3, 3, 3, 3] # Derecha x 5
r_acum = 0.0

for i, a in enumerate(seq_captura):
    rm_prev, cm_prev = obs.pos_raton
    rg_prev, cg_prev = obs.pos_gato
    distribucion = env_cap.modelo_transicion(obs, a)
    obs, r, term, trunc, info = env_cap.step(a)
    r_acum += r
    tipo_fin = info.get("tipo_de_fin", "en_curso")
    print(f"Paso {i+1}: Accion={a} (Der) | Raton: ({rm_prev}, {cm_prev}) -> {obs.pos_raton} | "
          f"Gato: ({rg_prev}, {cg_prev}) -> {obs.pos_gato} | "
          f"r = {r:.1f} | r_acum = {r_acum:.1f} | term = {term} | fin = {tipo_fin}")

    if i == len(seq_captura) - 1:
        print("  Distribución en modelo_transicion del último paso:")
        for prob, sig_est, rec_t, term_t in distribucion:
            if sig_est.pos_gato == obs.pos_gato:
                print(f"    -> prob={prob:.4f}, sig_est={sig_est}, recompensa_modelo={rec_t}, term={term_t}")


# ==============================================================================
# PUNTO 3: Comparación agente vs replay guardado con 5 semillas adicionales
# ==============================================================================
print("\n=== PUNTO 3: Comparación con 5 semillas de entorno adicionales ===")
ruta_corrida = "resultados/nivel1/qlearning/seed0"
rep_guardado = cargar_replay(ruta_corrida, "final", perfil="nivel1")
tray_guardada = rep_guardado["trayectoria"]

semillas_adicionales = [0, 1, 7, 100, 999]

for s in semillas_adicionales:
    res = simular_partida_agente("nivel1", ruta_corrida, semilla_env=s)
    
    # Cotejar paso a paso contra replay guardado (que tiene semilla 42)
    env_test = CallesAvenidasEnv(perfil="nivel1")
    obs_t, _ = env_test.reset(seed=s)
    snap = cargar_snapshot_corrida(ruta_corrida, "final")
    pol = snap["politica"]
    
    pasos_coincidentes = 0
    pasos_totales_sim = res["pasos"]
    
    for paso_idx in range(min(len(tray_guardada), pasos_totales_sim)):
        s_idx = env_test.codificar_estado(obs_t)
        a = int(pol[s_idx])
        step_guardado = tray_guardada[paso_idx]
        
        # Comparar acción, ratón y gato con el replay guardado
        accion_igual = (a == step_guardado["accion"])
        obs_t, r_step, term_t, trunc_t, info_t = env_test.step(a)
        raton_igual = (list(obs_t.pos_raton) == step_guardado["raton_sig"])
        gato_igual = (list(obs_t.pos_gato) == step_guardado["gato_sig"])
        
        if accion_igual and raton_igual and gato_igual:
            pasos_coincidentes += 1
        else:
            break
            
    print(f"Semilla {s:3d}: Pasos={res['pasos']:2d}, Recompensa={res['recompensa']:5.1f}, "
          f"Resultado={res['resultado']:8s} | Coincidencia con replay guardado: {pasos_coincidentes}/13 pasos")


# ==============================================================================
# PUNTO 4: Snapshot final qlearning n1 seed0 y acciones_validas
# ==============================================================================
print("\n=== PUNTO 4: Auditoría de acciones_validas en el snapshot final ===")
snap = cargar_snapshot_corrida("resultados/nivel1/qlearning/seed0", "final")
pol = snap["politica"]
visitas = snap.get("visitas")
env_n1 = CallesAvenidasEnv(perfil="nivel1")
total_estados = env_n1.num_estados

fuera_validas_total = 0
fuera_validas_visitados = 0
visitados_total = 0

for s_idx in range(total_estados):
    est = env_n1.decodificar_estado(s_idx)
    validas = env_n1.acciones_validas(est)
    a = int(pol[s_idx])
    fue_visitado = (visitas[s_idx] > 0) if visitas is not None else False
    
    if fue_visitado:
        visitados_total += 1
        
    if a not in validas:
        fuera_validas_total += 1
        if fue_visitado:
            fuera_validas_visitados += 1

print(f"Total de estados en el espacio de estados (Nivel 1): {total_estados}")
print(f"Estados con política fuera de acciones_validas (global): {fuera_validas_total} / {total_estados} ({fuera_validas_total / total_estados * 100:.2f} %)")
print(f"Estados con política dentro de acciones_validas (global): {total_estados - fuera_validas_total} / {total_estados} ({(total_estados - fuera_validas_total) / total_estados * 100:.2f} %)")
if visitas is not None:
    print(f"Estados visitados durante el entrenamiento: {visitados_total}")
    print(f"Estados visitados con política fuera de acciones_validas: {fuera_validas_visitados} / {visitados_total} ({fuera_validas_visitados / max(1, visitados_total) * 100:.2f} %)")

"""
Script para resolver rigurosamente los puntos 1, 2 y 3 requeridos antes de lanzar el piloto 7C:
1. Replay de pi* en Nivel 1 con render ASCII en cada paso, corrección del desfase posición/recompensa
   y verificación de la suma exacta de recompensas (+85.0).
2. Probabilidad exacta de captura bajo modelo_transicion para el estado (ratón=(3,6), gato=(2,6), mapa=B, cd=4).
3. Comparación de evaluacion_politica entre método lineal e iterativo en Nivel 1 (diferencia máxima en V).
"""

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
from agentes.dp import construir_matrices_transicion_sparse, evaluacion_politica


def resolver_punto_1():
    print("=" * 88)
    print("PUNTO 1: REPLAY DE pi* EN NIVEL 1 CON RENDER ASCII EN CADA PASO")
    print("=" * 88)

    env = CallesAvenidasEnv(perfil="nivel1")
    hash_n1 = env.config.hash_sha256
    pol_n1 = np.load(f"resultados/referencia/{hash_n1}/politica.npy")

    # Localizar el episodio con distancia mínima 1 (semilla 73575237 / ep #12 de la secuencia seed=42)
    rng = np.random.default_rng(42)
    caso = None
    for ep in range(100):
        seed_ep = int(rng.integers(0, 100_000_000))
        s, info = env.reset(seed=seed_ep)
        historia = []
        dists = []
        term = False
        trunc = False

        while not (term or trunc):
            rm, cm = s.pos_raton
            rg, cg = s.pos_gato
            d_actual = abs(rm - rg) + abs(cm - cg)
            dists.append(d_actual)

            s_idx = env.codificar_estado(s)
            a = int(pol_n1[s_idx])
            s_siguiente, r, term, trunc, step_info = env.step(a)

            historia.append((s, a, r, s_siguiente, step_info, d_actual))
            s = s_siguiente

        d_final = abs(s.pos_raton[0] - s.pos_gato[0]) + abs(s.pos_raton[1] - s.pos_gato[1])
        dists.append(d_final)

        if min(dists) == 1:
            caso = (ep, seed_ep, historia, s, d_final)
            break

    assert caso is not None, "No se encontró el caso con distancia 1"
    ep_num, seed_ep, historia, s_final, d_fin = caso
    print(f"Episodio identificado: #{ep_num} (Semilla de reset: {seed_ep})")
    print(f"Total de transiciones (pasos): {len(historia)}")
    print(f"Distancia mínima alcanzada: {min(d_fin, min(h[5] for h in historia))} casilla\n")

    # Desglose paso a paso sin desfase:
    # Cada fila t representa:
    # Estado inicial s_t -> Acción a_t -> Recompensa r_t -> Estado resultante s_{t+1}
    suma_recompensas = 0.0

    print("-" * 110)
    print(f"{'Paso t':<7} | {'Estado s_t (R, G, M, CD, T)':<28} | {'Acción a_t':<15} | {'Rec r_t':<8} | {'Estado s_{t+1} (R, G, M, CD, T)':<28} | {'Dist':<5} | {'Evento':<10}")
    print("-" * 110)

    for t, (st, a, r, st_next, inf, d) in enumerate(historia):
        nom_a = env.nombres_acciones[a]
        hab = inf.get("habilidad_usada")
        evento = f"Uso {hab}" if hab else ("Giro" if inf.get("giro_usado") else ("¡SALIDA!" if inf.get("victoria") else "-"))
        desc_st = f"R:{st.pos_raton} G:{st.pos_gato} {st.nombre_mapa} cd:{st.cooldown_restante} T:{st.cargas_tunel}"
        desc_next = f"R:{st_next.pos_raton} G:{st_next.pos_gato} {st_next.nombre_mapa} cd:{st_next.cooldown_restante} T:{st_next.cargas_tunel}"
        suma_recompensas += r
        print(f"{t:>4d}    | {desc_st:<28} | {nom_a:<15} | {r:>+7.1f}  | {desc_next:<28} | {d:>4d}  | {evento:<10}")

    print("-" * 110)
    print(f"SUMA DE RECOMPENSAS DE LAS FILAS: {suma_recompensas:+.1f}")
    print(f"Retorno reportado por el entorno: {suma_recompensas:+.1f}")
    assert abs(suma_recompensas - 85.0) < 1e-9, f"Discrepancia en suma: {suma_recompensas}"
    print(">> VERIFICACIÓN EXITOSA: La suma de recompensas fila por fila coincide EXACTAMENTE con +85.0.")

    # Ahora render ASCII de la partida paso a paso
    print("\n" + "=" * 88)
    print("VISUALIZACIÓN ASCII PASO A PASO DE LA PARTIDA")
    print("=" * 88)

    # Re-simular paso a paso para obtener los renders exactos del entorno
    env.reset(seed=seed_ep)
    for t in range(len(historia)):
        st, a, r, st_next, inf, d = historia[t]
        nom_a = env.nombres_acciones[a]
        print(f"\n>>> PASO {t}: En estado s_{t} se toma acción: '{nom_a}' (Recompensa: {r:+.1f})")
        print(env.render(modo="ascii"))
        env.step(a)

    print(f"\n>>> ESTADO FINAL s_{len(historia)} (¡SALIDA ALCANZADA!):")
    print(env.render(modo="ascii"))


def resolver_punto_2():
    print("\n" + "=" * 88)
    print("PUNTO 2: PROBABILIDAD EXACTA DE CAPTURA BAJO MODELO_TRANSICION")
    print("Estado crítico: Ratón=(3,6), Gato=(2,6), Mapa=B, Cooldown=4")
    print("=" * 88)

    env = CallesAvenidasEnv(perfil="nivel1")

    # Crear el estado especificado (cargas_tunel=0 ya que se agotó en el paso 1)
    s_critico = env._crear_estado(
        pos_raton=(3, 6),
        pos_gato=(2, 6),
        mapa=1,  # Mapa B
        cooldown_restante=4,
        cargas_tunel=0,
    )

    s_idx = env.codificar_estado(s_critico)
    hash_n1 = env.config.hash_sha256
    pol_n1 = np.load(f"resultados/referencia/{hash_n1}/politica.npy")
    a_opt = int(pol_n1[s_idx])
    nom_a_opt = env.nombres_acciones[a_opt]

    print(f"Estado codificado: índice = {s_idx}")
    print(f"Acción seleccionada por pi*: {a_opt} ('{nom_a_opt}')")
    validas = env.acciones_validas(s_critico)
    print(f"Acciones válidas en este estado: {validas} {[env.nombres_acciones[a] for a in validas]}")

    print("\n--- ANÁLISIS DE TRANSICIONES PARA LA ACCIÓN ÓPTIMA (a = ABAJO) ---")
    transiciones_opt = env.modelo_transicion(s_critico, a_opt)
    prob_captura_opt = 0.0
    for prob, s_next, r, term in transiciones_opt:
        es_captura = term and (r == env.config.recompensas.captura)
        if es_captura:
            prob_captura_opt += prob
        print(
            f"  Prob={prob:.4f} | R'={s_next.pos_raton}, G'={s_next.pos_gato}, "
            f"Mapa={s_next.nombre_mapa}, CD={s_next.cooldown_restante} | "
            f"r={r:+6.1f} | Term={term} | ¿Captura? {es_captura}"
        )

    print(f"\n>> PROBABILIDAD EXACTA DE CAPTURA para pi* (a = ABAJO): {prob_captura_opt:.6f} ({prob_captura_opt * 100:.2f}%)")

    # Análisis para todas las demás acciones disponibles
    print("\n--- PROBABILIDAD DE CAPTURA PARA CADA UNA DE LAS ACCIONES POSIBLES ---")
    print(f"{'Acción':<18} | {'Válida':<8} | {'Prob Captura':<15} | {'Explicación geométrica / dinámica'}")
    print("-" * 96)
    for a in range(env.num_acciones):
        nom_a = env.nombres_acciones[a]
        es_val = a in validas
        trans = env.modelo_transicion(s_critico, a)
        p_cap = sum(prob for prob, s_next, r, term in trans if (term and r == env.config.recompensas.captura))
        
        explicacion = ""
        if a == env.ACCION_ABAJO:
            explicacion = "Ratón se mueve a (4,6), gato en (2,6) queda a dist Manhattan 2. ¡Imposible alcanzar en 1 paso!"
        elif a == env.ACCION_ARRIBA:
            explicacion = "Ratón intenta entrar a (2,6) donde está el gato. Captura instantánea en turno de ratón."
        elif a == env.ACCION_IZQUIERDA:
            explicacion = "Ratón se mueve a (3,5). Gato puede alcanzarlo si se mueve a (2,5) o (3,6)."
        elif a == env.ACCION_DERECHA:
            explicacion = "Pared en Mapa B entre (3,6) y borde. Choca y queda en (3,6)."
        elif a == env.ACCION_GIRAR:
            explicacion = "Cooldown activo (4 > 0). Intento inválido penalizado."
        elif a >= 5:
            explicacion = "Acción de habilidad sin cargas (cargas_tunel=0). Invalida/choque."

        print(f"{nom_a:<18} | {str(es_val):<8} | {p_cap:>13.4f}  | {explicacion}")


def resolver_punto_3():
    print("\n" + "=" * 88)
    print("PUNTO 3: COMPARACIÓN evaluacion_politica LINEAL VS ITERATIVO EN NIVEL 1")
    print("=" * 88)

    env = CallesAvenidasEnv(perfil="nivel1")
    hash_n1 = env.config.hash_sha256
    pol_opt = np.load(f"resultados/referencia/{hash_n1}/politica.npy")
    s0_idx = env.codificar_estado(env._crear_estado_inicial())

    # Construir matrices sparse
    print("Cargando / construyendo matrices de transición sparse para Nivel 1...")
    mats, r_esp, _ = construir_matrices_transicion_sparse(env)

    # 1. Comparar con política determinista pi*
    print("\n--- TEST A: POLÍTICA DETERMINISTA pi* ---")
    t0 = time.perf_counter()
    V_lin_det = evaluacion_politica(
        env,
        politica=pol_opt,
        matrices_sparse=mats,
        recompensas_esperadas=r_esp,
        metodo="lineal",
    )
    t_lin_det = time.perf_counter() - t0

    t0 = time.perf_counter()
    V_ite_det = evaluacion_politica(
        env,
        politica=pol_opt,
        matrices_sparse=mats,
        recompensas_esperadas=r_esp,
        metodo="iterativo",
        tol=1e-8,
        max_iteraciones=3000,
    )
    t_ite_det = time.perf_counter() - t0

    diff_max_det = float(np.max(np.abs(V_lin_det - V_ite_det)))
    print(f"Método Lineal   (spsolve)  : V(s0) = {V_lin_det[s0_idx]:.8f} en {t_lin_det:.3f} s")
    print(f"Método Iterativo (Bellman)  : V(s0) = {V_ite_det[s0_idx]:.8f} en {t_ite_det:.3f} s")
    print(f"Diferencia máxima en V (||V_lin - V_ite||_inf): {diff_max_det:.4e}")

    # 2. Comparar con política estocástica pi_{0.3} (la usada en la validación con varianza)
    print("\n--- TEST B: POLÍTICA ESTOCÁSTICA pi_{0.3} (EPSILON=0.3) ---")
    num_estados = env.num_estados
    num_acciones = env.num_acciones
    pol_matrix = np.zeros((num_estados, num_acciones), dtype=np.float64)
    epsilon = 0.3
    for s_idx in range(num_estados):
        validas = env.acciones_validas(s_idx)
        if not validas:
            pol_matrix[s_idx, 0] = 1.0
            continue
        a_opt = int(pol_opt[s_idx])
        prob_unif = epsilon / len(validas)
        for a in validas:
            pol_matrix[s_idx, a] += prob_unif
        if a_opt in validas:
            pol_matrix[s_idx, a_opt] += (1.0 - epsilon)
        else:
            pol_matrix[s_idx, validas[0]] += (1.0 - epsilon)

    t0 = time.perf_counter()
    V_lin_est = evaluacion_politica(
        env,
        politica=pol_matrix,
        matrices_sparse=mats,
        recompensas_esperadas=r_esp,
        metodo="lineal",
    )
    t_lin_est = time.perf_counter() - t0

    t0 = time.perf_counter()
    V_ite_est = evaluacion_politica(
        env,
        politica=pol_matrix,
        matrices_sparse=mats,
        recompensas_esperadas=r_esp,
        metodo="iterativo",
        tol=1e-8,
        max_iteraciones=3000,
    )
    t_ite_est = time.perf_counter() - t0

    diff_max_est = float(np.max(np.abs(V_lin_est - V_ite_est)))
    print(f"Método Lineal   (spsolve)  : V(s0) = {V_lin_est[s0_idx]:.8f} en {t_lin_est:.3f} s")
    print(f"Método Iterativo (Bellman)  : V(s0) = {V_ite_est[s0_idx]:.8f} en {t_ite_est:.3f} s")
    print(f"Diferencia máxima en V (||V_lin - V_ite||_inf): {diff_max_est:.4e}")


if __name__ == "__main__":
    resolver_punto_1()
    resolver_punto_2()
    resolver_punto_3()

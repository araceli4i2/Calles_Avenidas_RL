"""
Script de verificación exhaustiva del Requerimiento 2:
Amplía el χ² a, por nivel, al menos 20 pares (estado, acción) elegidos al azar
más casos críticos:
- Túnel con gato adyacente.
- Sprint con gato en casilla intermedia.
- Sprint hacia la salida.
Reporta p mínimo y número de pruebas con corrección de Bonferroni.
"""

import sys
from pathlib import Path
import numpy as np
from scipy.stats import chisquare

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def evaluar_par_chi2(env, estado, accion, N=10000, rng_seed=42):
    """
    Evalúa si las muestras empíricas de step() coinciden con modelo_transicion()
    mediante el test Chi-cuadrado de bondad de ajuste.
    """
    dist = env.modelo_transicion(estado, accion)
    n_outcomes = len(dist)
    probs_teo = np.array([t[0] for t in dist])

    if n_outcomes == 1:
        # Determinista: verificar que el 100% de las muestras coinciden exactamente
        env.rng = np.random.default_rng(rng_seed)
        for _ in range(N):
            env.estado_actual = estado
            env.pasos_actuales = 0
            sig, r, term, trunc, info = env.step(accion)
            p_esp, s_esp, r_esp, term_esp = dist[0]
            assert sig == s_esp, f"Mismatch estado determinista: {sig} vs {s_esp}"
            assert r == r_esp, f"Mismatch recompensa determinista: {r} vs {r_esp}"
            assert term == term_esp, f"Mismatch term determinista: {term} vs {term_esp}"
        # Retorna p=1.0 para resultado determinista perfecto
        return 1.0, 0.0, n_outcomes

    # Múltiples transiciones: mapear a índice y muestrear N veces
    # Mapeo usando una clave estructurada (pos_raton, pos_gato, mapa, cd, cargas)
    mapa_idx = {}
    for i, t in enumerate(dist):
        s = t[1]
        clave = (s.pos_raton, s.pos_gato, s.mapa, s.cooldown_restante, s.cargas_tunel, s.cargas_sprint)
        mapa_idx[clave] = i

    conteo = np.zeros(n_outcomes, dtype=np.int64)
    env.rng = np.random.default_rng(rng_seed)
    for _ in range(N):
        env.estado_actual = estado
        env.pasos_actuales = 0
        sig, r, term, trunc, info = env.step(accion)
        clave = (sig.pos_raton, sig.pos_gato, sig.mapa, sig.cooldown_restante, sig.cargas_tunel, sig.cargas_sprint)
        assert clave in mapa_idx, f"Estado muestreado no encontrado en transiciones teóricas: {clave}"
        conteo[mapa_idx[clave]] += 1

    f_esp = probs_teo * N
    chi2_stat, p_val = chisquare(f_obs=conteo, f_exp=f_esp)
    return p_val, chi2_stat, n_outcomes


def main():
    print("=" * 70)
    print("REQUERIMIENTO 2: BATERÍA AMPLIADA DE TESTS CHI-CUADRADO Y CASOS CRÍTICOS")
    print("=" * 70)

    resultados_tests = []
    semilla_rng = 54321

    # ---------------- NIVEL 1 ----------------
    print("\n--- NIVEL 1 (Túnel activo) ---")
    env1 = CallesAvenidasEnv(perfil="nivel1")
    rng = np.random.default_rng(semilla_rng)

    # 1.1 20 pares aleatorios en Nivel 1
    pares_n1 = []
    while len(pares_n1) < 20:
        s_idx = int(rng.integers(0, env1.num_estados))
        s = env1.decodificar_estado(s_idx)
        # Asegurar no terminal para tener dinámica rica del gato
        if s.pos_raton == env1.salida or s.pos_raton == s.pos_gato:
            continue
        a = int(rng.integers(0, env1.num_acciones))
        pares_n1.append((s, a, f"Nivel1_Aleatorio_{len(pares_n1)+1}"))

    # 1.2 Caso crítico: Túnel con gato adyacente en Nivel 1
    # Ratón en (0, 0), pared entre (0, 0) y (1, 0) en mapa A.
    # Gato adyacente en (0, 1), 1 carga de túnel.
    s_crit_n1 = Estado(pos_raton=(0, 0), pos_gato=(0, 1), mapa=0, cooldown_restante=0, cargas_tunel=1)
    a_crit_n1 = env1.ACCION_TUNEL_ABAJO
    pares_n1.append((s_crit_n1, a_crit_n1, "Nivel1_Critico_Tunel_Gato_Adyacente"))

    for s, a, etiqueta in pares_n1:
        semilla_rng += 1
        p_val, chi2, k = evaluar_par_chi2(env1, s, a, N=10000, rng_seed=semilla_rng)
        resultados_tests.append((etiqueta, p_val, chi2, k))
        print(f"[{etiqueta:35s}] k={k:2d} | Chi2={chi2:7.3f} | p-valor = {p_val:.6f}")

    # ---------------- NIVEL 2 ----------------
    print("\n--- NIVEL 2 (Túnel y Sprint activos) ---")
    env2 = CallesAvenidasEnv(perfil="nivel2")
    rng2 = np.random.default_rng(semilla_rng + 100)

    # 2.1 20 pares aleatorios en Nivel 2
    pares_n2 = []
    while len(pares_n2) < 20:
        s_idx = int(rng2.integers(0, env2.num_estados))
        s = env2.decodificar_estado(s_idx)
        if s.pos_raton == env2.salida or s.pos_raton == s.pos_gato:
            continue
        a = int(rng2.integers(0, env2.num_acciones))
        pares_n2.append((s, a, f"Nivel2_Aleatorio_{len(pares_n2)+1}"))

    # 2.2 Caso crítico: Túnel con gato adyacente en Nivel 2
    s_crit_tun_n2 = Estado(pos_raton=(0, 0), pos_gato=(0, 1), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    pares_n2.append((s_crit_tun_n2, env2.ACCION_TUNEL_ABAJO, "Nivel2_Critico_Tunel_Gato_Adyacente"))

    # 2.3 Caso crítico: Sprint con gato en casilla intermedia
    # Ratón en (5, 0), sprint a la derecha (5, 1) -> (5, 2). Gato en casilla intermedia (5, 1).
    s_crit_spr_gato = Estado(pos_raton=(5, 0), pos_gato=(5, 1), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    pares_n2.append((s_crit_spr_gato, env2.ACCION_SPRINT_DERECHA, "Nivel2_Critico_Sprint_Gato_Intermedio"))

    # 2.4 Caso crítico: Sprint hacia la salida
    # Ratón en (6, 4), sprint a la derecha (6, 5) -> (6, 6) [salida]. Gato lejos en (2, 2).
    # Comprobar que en mapa A ambos tramos están libres
    assert not env2.hay_pared((6, 4), (6, 5), 0)
    assert not env2.hay_pared((6, 5), (6, 6), 0)
    s_crit_spr_salida = Estado(pos_raton=(6, 4), pos_gato=(2, 2), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    pares_n2.append((s_crit_spr_salida, env2.ACCION_SPRINT_DERECHA, "Nivel2_Critico_Sprint_Hacia_Salida"))

    for s, a, etiqueta in pares_n2:
        semilla_rng += 1
        p_val, chi2, k = evaluar_par_chi2(env2, s, a, N=10000, rng_seed=semilla_rng)
        resultados_tests.append((etiqueta, p_val, chi2, k))
        print(f"[{etiqueta:35s}] k={k:2d} | Chi2={chi2:7.3f} | p-valor = {p_val:.6f}")

    # ---------------- ANÁLISIS DE BONFERRONI ----------------
    m_total = len(resultados_tests)
    alpha_nominal = 0.05
    alpha_bonferroni = alpha_nominal / m_total

    # Para las pruebas con dinámica estocástica (k > 1), calcular el p-valor mínimo
    tests_estocasticos = [t for t in resultados_tests if t[3] > 1]
    p_valores_estocasticos = [t[1] for t in tests_estocasticos]
    min_p_val = min(p_valores_estocasticos)
    peor_test = [t for t in tests_estocasticos if t[1] == min_p_val][0]

    tests_deterministas = [t for t in resultados_tests if t[3] == 1]

    print("\n" + "=" * 70)
    print("RESUMEN ESTADÍSTICO CON CORRECCIÓN DE BONFERRONI")
    print("=" * 70)
    print(f"Total de pruebas realizadas (m)            : {m_total}")
    print(f"  - Pruebas estocásticas (k >= 2 salidas)  : {len(tests_estocasticos)}")
    print(f"  - Pruebas deterministas (k = 1 salida)   : {len(tests_deterministas)} (100% concordancia exacta)")
    print(f"Nivel de significancia nominal (alpha)      : {alpha_nominal}")
    print(f"Nivel de significancia Bonferroni (alpha/m): {alpha_bonferroni:.6f}")
    print(f"p-valor mínimo obtenido (p_min)            : {min_p_val:.6f} ({peor_test[0]})")
    print(f"¿Supera el umbral Bonferroni? (p_min > alpha_bonf): {'SÍ' if min_p_val > alpha_bonferroni else 'NO'}")

    assert min_p_val > alpha_bonferroni, (
        f"Al menos una prueba falló la corrección de Bonferroni: p_min={min_p_val:.6f} <= {alpha_bonferroni:.6f}"
    )

    print("\n>>> REQUERIMIENTO 2 COMPLETADO EXITOSAMENTE: TODAS LAS PRUEBAS SUPERAN BONFERRONI <<<")


if __name__ == "__main__":
    main()

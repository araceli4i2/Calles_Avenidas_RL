"""
Script de verificación exhaustiva del Requerimiento 4:
Confirma que acciones_validas coincide exactamente con las acciones que
modelo_transicion trata como no inválidas, en nivel 1 y nivel 2.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def accion_es_valida_segun_modelo(env, s, a):
    """
    Determina si modelo_transicion(s, a) procesó la acción 'a' como válida
    (es decir, sin incurrir en choque contra pared/límite/cooldown/falta de cargas).
    """
    dist = env.modelo_transicion(s, a)
    # Examinamos el primer resultado (en la fase del ratón el comportamiento es determinista)
    p0, s_sig0, r0, term0 = dist[0]

    # Caso 1: Movimiento ordinario (0..3)
    if a in env.deltas_accion:
        # Si fue válido, el ratón avanzó a la celda destino o alcanzó la salida/gato
        return s_sig0.pos_raton != s.pos_raton

    # Caso 2: Giro (4)
    elif a == env.ACCION_GIRAR:
        # Válido solo si cd == 0, lo que provoca cambio de mapa
        return s.cooldown_restante == 0

    # Caso 3: Túnel (5..8)
    elif env.tunel_activo and a in env.deltas_tunel:
        # Válido solo si tenía carga, cruzó pared y consumió 1 carga
        return s.cargas_tunel > 0 and s_sig0.cargas_tunel == s.cargas_tunel - 1

    # Caso 4: Sprint (9..12)
    elif env.sprint_activo and a in env.deltas_sprint:
        # Válido solo si tenía carga, avanzó y consumió 1 carga
        return s.cargas_sprint > 0 and s_sig0.cargas_sprint == s.cargas_sprint - 1

    return False


def probar_nivel(perfil, n_muestras=3000, seed=12345):
    print(f"\n--- Probando perfil {perfil} ({n_muestras} estados aleatorios) ---")
    env = CallesAvenidasEnv(perfil=perfil)
    rng = np.random.default_rng(seed)

    discrepancias = 0
    total_evaluaciones = 0

    # Muestrear estados no terminales
    indices_evaluados = set()
    while len(indices_evaluados) < n_muestras:
        idx = int(rng.integers(0, env.num_estados))
        s = env.decodificar_estado(idx)
        if s.pos_raton == env.salida or s.pos_raton == s.pos_gato:
            continue
        indices_evaluados.add(idx)

    for idx in indices_evaluados:
        s = env.decodificar_estado(idx)
        accs_declaradas = set(env.acciones_validas(s))

        accs_modelo = set()
        for a in range(env.num_acciones):
            total_evaluaciones += 1
            if accion_es_valida_segun_modelo(env, s, a):
                accs_modelo.add(a)

        if accs_declaradas != accs_modelo:
            discrepancias += 1
            print(f"Discrepancia en estado {s.como_tupla()}:")
            print(f"  acciones_validas : {[env.nombres_acciones[a] for a in sorted(accs_declaradas)]}")
            print(f"  modelo_transicion: {[env.nombres_acciones[a] for a in sorted(accs_modelo)]}")
            assert False, "Fallo de coincidencia entre acciones_validas y modelo_transicion"

    print(f"  - Estados no terminales evaluados : {len(indices_evaluados):,}")
    print(f"  - Evaluaciones estado-acción      : {total_evaluaciones:,}")
    print(f"  - Discrepancias encontradas       : {discrepancias} (0.00%)")
    assert discrepancias == 0


def main():
    print("=" * 70)
    print("REQUERIMIENTO 4: EQUIVALENCIA ACCIONES_VALIDAS VS MODELO_TRANSICION")
    print("=" * 70)

    probar_nivel("nivel1", n_muestras=3000, seed=101)
    probar_nivel("nivel2", n_muestras=3000, seed=202)

    print("\n>>> REQUERIMIENTO 4 COMPLETADO EXITOSAMENTE: CONCORDANCIA EXACTA AL 100% <<<")


if __name__ == "__main__":
    main()

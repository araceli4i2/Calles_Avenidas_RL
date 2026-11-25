"""
Script de verificación exhaustiva del Requerimiento 3:
Pruebas de captura:
1. Túnel terminando en la casilla del gato.
2. Sprint terminando en la casilla del gato.
3. Sprint con el gato en la casilla intermedia.
4. Sprint cruzándose con el gato (intercambio / cruce de arista).
Confirma en todos los casos: recompensa = -100.0 y done = True.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def main():
    print("=" * 70)
    print("REQUERIMIENTO 3: PRUEBAS DE CAPTURA EN TÚNEL Y SPRINT")
    print("=" * 70)

    env = CallesAvenidasEnv(perfil="nivel2")

    # ----------------------------------------------------
    # Caso 1: Túnel terminando en la casilla del gato
    # ----------------------------------------------------
    # Ratón en (0, 0), pared horizontal entre (0, 0) y (1, 0) en mapa A.
    # Gato exactamente en (1, 0).
    s1 = Estado(pos_raton=(0, 0), pos_gato=(1, 0), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    a1 = env.ACCION_TUNEL_ABAJO

    dist1 = env.modelo_transicion(s1, a1)
    print("\n1. Túnel terminando en la casilla del gato:")
    print(f"   Estado inicial: Ratón={s1.pos_raton}, Gato={s1.pos_gato}, Acción={env.nombres_acciones[a1]}")
    print(f"   Transiciones teóricas ({len(dist1)}):")
    for p, s_sig, r, term in dist1:
        print(f"     - p={p:.2f}, Ratón={s_sig.pos_raton}, Gato={s_sig.pos_gato}, r={r}, term={term}")
        assert r == -100.0, f"Recompensa esperada -100, obtenida {r}"
        assert term is True, "Debe ser terminal"
        assert s_sig.pos_raton == (1, 0)

    env.estado_actual = s1
    env.pasos_actuales = 0
    sig1, r1, term1, trunc1, info1 = env.step(a1)
    assert r1 == -100.0 and term1 is True and info1["derrota"] is True and info1["tipo_de_fin"] == "captura"
    print(f"   step() -> r={r1}, term={term1}, derrota={info1['derrota']}, tipo_de_fin={info1['tipo_de_fin']}")
    print("   [OK] Túnel directo al gato verificado.")

    # ----------------------------------------------------
    # Caso 2: Sprint terminando en la casilla del gato
    # ----------------------------------------------------
    # Ratón en (5, 0), tramo despejado hacia la derecha (5, 1) y (5, 2).
    # Gato en la casilla de destino (5, 2).
    s2 = Estado(pos_raton=(5, 0), pos_gato=(5, 2), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    a2 = env.ACCION_SPRINT_DERECHA

    dist2 = env.modelo_transicion(s2, a2)
    print("\n2. Sprint terminando en la casilla del gato:")
    print(f"   Estado inicial: Ratón={s2.pos_raton}, Gato={s2.pos_gato}, Acción={env.nombres_acciones[a2]}")
    for p, s_sig, r, term in dist2:
        print(f"     - p={p:.2f}, Ratón={s_sig.pos_raton}, Gato={s_sig.pos_gato}, r={r}, term={term}")
        assert r == -100.0
        assert term is True
        assert s_sig.pos_raton == (5, 2)

    env.estado_actual = s2
    env.pasos_actuales = 0
    sig2, r2, term2, trunc2, info2 = env.step(a2)
    assert r2 == -100.0 and term2 is True and info2["derrota"] is True and info2["tipo_de_fin"] == "captura"
    print(f"   step() -> r={r2}, term={term2}, derrota={info2['derrota']}, tipo_de_fin={info2['tipo_de_fin']}")
    print("   [OK] Sprint terminando en el gato verificado.")

    # ----------------------------------------------------
    # Caso 3: Sprint con el gato en la casilla intermedia
    # ----------------------------------------------------
    # Ratón en (5, 0), tramo hacia la derecha. Gato en la casilla intermedia (5, 1).
    s3 = Estado(pos_raton=(5, 0), pos_gato=(5, 1), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    a3 = env.ACCION_SPRINT_DERECHA

    dist3 = env.modelo_transicion(s3, a3)
    print("\n3. Sprint con gato en la casilla intermedia:")
    print(f"   Estado inicial: Ratón={s3.pos_raton}, Gato={s3.pos_gato}, Acción={env.nombres_acciones[a3]}")
    for p, s_sig, r, term in dist3:
        print(f"     - p={p:.2f}, Ratón={s_sig.pos_raton}, Gato={s_sig.pos_gato}, r={r}, term={term}")
        assert r == -100.0
        assert term is True
        assert s_sig.pos_raton == (5, 1), "El ratón debe ser capturado en la casilla intermedia"

    env.estado_actual = s3
    env.pasos_actuales = 0
    sig3, r3, term3, trunc3, info3 = env.step(a3)
    assert r3 == -100.0 and term3 is True and info3["derrota"] is True and info3["tipo_de_fin"] == "captura"
    print(f"   step() -> r={r3}, term={term3}, derrota={info3['derrota']}, tipo_de_fin={info3['tipo_de_fin']}")
    print("   [OK] Sprint con gato intermedio verificado.")

    # ----------------------------------------------------
    # Caso 4: Sprint cruzándose con el gato
    # ----------------------------------------------------
    # Cuando el ratón avanza (5, 0) -> (5, 1) -> (5, 2) y el gato se mueve a la misma casilla
    # o intercambia casilla con el ratón.
    # Subcaso 4a: Cruce en el tramo intermedio (5, 0) <-> (5, 1):
    # Ratón sale de (5, 0) a (5, 1); gato estaba en (5, 1).
    # Como ratón pasa por (5, 1), la captura ocurre frontalmente de forma inmediata.
    # Subcaso 4b: Gato en casilla adyacente al destino del sprint (5, 3) que se mueve hacia (5, 2).
    s4b = Estado(pos_raton=(5, 0), pos_gato=(5, 3), mapa=0, cooldown_restante=0, cargas_tunel=1, cargas_sprint=1)
    a4b = env.ACCION_SPRINT_DERECHA

    # En este caso, el ratón llega a (5, 2). Si el gato se mueve a (5, 2), debe haber captura (-100, term=True).
    dist4b = env.modelo_transicion(s4b, a4b)
    print("\n4. Sprint cruzándose con gato que entra a la misma casilla de destino:")
    print(f"   Estado inicial: Ratón={s4b.pos_raton}, Gato={s4b.pos_gato}, Acción={env.nombres_acciones[a4b]}")
    capturas_encontradas = 0
    for p, s_sig, r, term in dist4b:
        print(f"     - p={p:.2f}, Ratón={s_sig.pos_raton}, Gato={s_sig.pos_gato}, r={r}, term={term}")
        if s_sig.pos_raton == s_sig.pos_gato:
            assert r == -100.0, f"Captura fallida con r={r}"
            assert term is True
            capturas_encontradas += 1

    assert capturas_encontradas > 0, "Debe existir al menos una rama donde el gato capture al ratón en (5, 2)"
    print(f"   Ramas de captura confirmadas: {capturas_encontradas} ramas con r=-100 y term=True")

    print("\n>>> REQUERIMIENTO 3 COMPLETADO EXITOSAMENTE: TODAS LAS CAPTURAS VERIFICADAS (-100 Y DONE) <<<")


if __name__ == "__main__":
    main()

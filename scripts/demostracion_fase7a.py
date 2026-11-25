"""
Script de demostración para la Fase 7A:
- Imprime num_estados y num_acciones para nivel0, nivel1 y nivel2.
- Ejecuta y renderiza una partida corta en nivel2 donde se utiliza un túnel y un sprint.
"""

import sys
from pathlib import Path

# Asegurar que la raíz del proyecto esté en sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def main():
    print("=" * 70)
    print("FASE 7A: MÉTRICAS DE ESPACIOS DE ESTADOS Y ACCIONES POR NIVEL")
    print("=" * 70)

    for nivel in ["nivel0", "nivel1", "nivel2"]:
        env = CallesAvenidasEnv(perfil=nivel)
        habs = []
        if env.tunel_activo:
            habs.append(f"Túnel ({env.cargas_max_tunel} carga)")
        if env.sprint_activo:
            habs.append(f"Sprint ({env.cargas_max_sprint} carga)")
        habs_str = ", ".join(habs) if habs else "Ninguna (nivel base)"

        print(f"[{nivel.upper()}]")
        print(f"  - Habilidades activas : {habs_str}")
        print(f"  - num_estados         : {env.num_estados:,} estados")
        print(f"  - num_acciones        : {env.num_acciones} acciones")
        print(f"  - Lista de acciones   : {env.nombres_acciones}")
        print()

    print("=" * 70)
    print("DEMOSTRACIÓN DE PARTIDA CORTA EN NIVEL 2 CON USO DE TÚNEL Y SPRINT")
    print("=" * 70)

    # Crear entorno en nivel2
    env = CallesAvenidasEnv(perfil="nivel2")
    # Fijamos semilla para total reproducibilidad
    obs, info = env.reset(seed=100)

    print("\n--- ESTADO INICIAL ---")
    print(f"Posición Ratón: {obs.pos_raton}, Gato: {obs.pos_gato}, Mapa: {obs.nombre_mapa}")
    print(f"Cargas: Túnel={obs.cargas_tunel}, Sprint={obs.cargas_sprint}, Cooldown: {obs.cooldown_restante}")
    env.render(modo="human")

    # En el tablero 7x7 mapa A:
    # Inicio ratón en (0, 0).
    # Entre (0, 0) y (1, 0) hay una pared horizontal canónica.
    # Por tanto, ACCION_ABAJO (1) choca, pero ACCION_TUNEL_ABAJO (6) es válida y atraviesa la pared.
    print("\n>>> PASO 1: Ratón ejecuta TÚNEL ABAJO (acción 6) a través de la pared...")
    accion_tunel = env.ACCION_TUNEL_ABAJO
    obs, recompensa, terminado, truncado, info = env.step(accion_tunel)
    print(f"Resultado: Acción={env.nombres_acciones[accion_tunel]}, Recompensa={recompensa}, Habilidad={info['habilidad_usada']}")
    print(f"Posición Ratón: {obs.pos_raton}, Gato: {obs.pos_gato}, Cargas: Túnel={obs.cargas_tunel}, Sprint={obs.cargas_sprint}")
    env.render(modo="human")

    # Desde (1, 0), comprobemos hacia la derecha o hacia abajo
    # En mapa A, desde (1, 0): hacia la derecha (1, 1) y (1, 2)
    # Verifiquemos si las acciones válidas permiten sprint a la derecha (12)
    accs_validas = env.acciones_validas(obs)
    print(f"\nAcciones válidas desde {obs.pos_raton}: {[env.nombres_acciones[a] for a in accs_validas]}")

    if env.ACCION_SPRINT_DERECHA in accs_validas:
        accion_sprint = env.ACCION_SPRINT_DERECHA
        dir_nombre = "DERECHA"
    elif env.ACCION_SPRINT_ABAJO in accs_validas:
        accion_sprint = env.ACCION_SPRINT_ABAJO
        dir_nombre = "ABAJO"
    else:
        # Si no hay sprint directo, damos un paso normal a una casilla con sprint despejado
        # Tomamos el primer movimiento válido
        mov_a = [a for a in accs_validas if a in [0, 1, 2, 3]][0]
        print(f"\n>>> Paso intermedio: {env.nombres_acciones[mov_a]}...")
        obs, recompensa, terminado, truncado, info = env.step(mov_a)
        env.render(modo="human")
        accs_validas = env.acciones_validas(obs)
        accion_sprint = [a for a in accs_validas if a in [9, 10, 11, 12]][0]
        dir_nombre = env.nombres_acciones[accion_sprint]

    print(f"\n>>> PASO 2: Ratón ejecuta SPRINT {dir_nombre} (acción {accion_sprint}) avanzando 2 casillas...")
    obs, recompensa, terminado, truncado, info = env.step(accion_sprint)
    print(f"Resultado: Acción={env.nombres_acciones[accion_sprint]}, Recompensa={recompensa}, Habilidad={info['habilidad_usada']}")
    print(f"Posición Ratón: {obs.pos_raton}, Gato: {obs.pos_gato}, Cargas: Túnel={obs.cargas_tunel}, Sprint={obs.cargas_sprint}")
    env.render(modo="human")

    print("\n--- Demostración completada exitosamente ---")


if __name__ == "__main__":
    main()

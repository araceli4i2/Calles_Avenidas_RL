"""
Script para demostrar el render() en 4 pasos consecutivos incluyendo un giro de paredes.
Permite confirmar visualmente el cambio de mapa (A <-> B), cooldown y posiciones.
"""

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv


def demostrar_4_pasos():
    config = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=config)

    print("=================================================================")
    print("DEMOSTRACIÓN DE RENDER(): 4 PASOS CONSECUTIVOS CON GIRO DE MAPA")
    print("=================================================================\n")

    # Paso 0: Reset
    estado, info = env.reset(seed=100)
    print(">>> ESTADO INICIAL TRAS RESET:")
    print(env.render(modo="ascii"))
    print(f"Info: {info}\n")

    # Paso 1: Mover a la derecha (0, 0) -> (0, 1) en Mapa A
    accion_1 = env.ACCION_DERECHA
    estado, recompensa, terminado, truncado, info = env.step(accion_1)
    print(f">>> PASO 1: Acción DERECHA (Acción {accion_1})")
    print(env.render(modo="ascii"))
    print(f"Recompensa: {recompensa} | Info: {info}\n")

    # Paso 2: GIRAR paredes (A -> B)
    accion_2 = env.ACCION_GIRAR
    estado, recompensa, terminado, truncado, info = env.step(accion_2)
    print(f">>> PASO 2: Acción GIRAR (Acción {accion_2}) [CONMUTACIÓN A <-> B]")
    print(env.render(modo="ascii"))
    print(f"Recompensa: {recompensa} | Info: {info}\n")

    # Paso 3: Mover hacia abajo (0, 1) -> (1, 1) en Mapa B
    accion_3 = env.ACCION_ABAJO
    estado, recompensa, terminado, truncado, info = env.step(accion_3)
    print(f">>> PASO 3: Acción ABAJO (Acción {accion_3}) [EN MAPA B]")
    print(env.render(modo="ascii"))
    print(f"Recompensa: {recompensa} | Info: {info}\n")

    # Paso 4: Mover nuevamente (ej. ABAJO o DERECHA) en Mapa B
    accion_4 = env.ACCION_ABAJO
    estado, recompensa, terminado, truncado, info = env.step(accion_4)
    print(f">>> PASO 4: Acción ABAJO (Acción {accion_4}) [EN MAPA B, COOLDOWN DECREMENTADO]")
    print(env.render(modo="ascii"))
    print(f"Recompensa: {recompensa} | Info: {info}\n")


if __name__ == "__main__":
    demostrar_4_pasos()

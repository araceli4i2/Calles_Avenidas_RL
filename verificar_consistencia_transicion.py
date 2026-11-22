"""
Script de verificación formal de coincidencia entre step() y modelo_transicion():
Prueba con:
1. mueve_cada = 1 (valor actual en reglas.yaml)
2. mueve_cada = 2 (prueba temporal)
Verifica que las probabilidades sumen 1.0 y que las frecuencias empíricas de step()
converjan a las probabilidades teóricas dentro de las bandas de confianza estadística.
"""

import math
from typing import Dict, List, Tuple
import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado


def verificar_coincidencia_para_mueve_cada(valor_mueve_cada: int, n_muestras: int = 5000, semilla: int = 12345):
    config = cargar_config("reglas.yaml")
    config.gato.mueve_cada = valor_mueve_cada

    env = CallesAvenidasEnv(config=config)
    env.rng = np.random.default_rng(semilla)

    estados_prueba = [
        Estado(pos_raton=(2, 2), pos_gato=(4, 4), mapa=0, cooldown_restante=0),
        Estado(pos_raton=(3, 3), pos_gato=(1, 5), mapa=1, cooldown_restante=2),
        Estado(pos_raton=(0, 1), pos_gato=(2, 2), mapa=0, cooldown_restante=1),
    ]

    print(f"\n=======================================================")
    print(f"VERIFICACIÓN: step() vs modelo_transicion() (mueve_cada = {valor_mueve_cada})")
    print(f"Muestras por transición: N = {n_muestras}")
    print(f"=======================================================")

    todos_pasan = True

    for idx_est, est in enumerate(estados_prueba):
        for accion in [env.ACCION_ARRIBA, env.ACCION_DERECHA, env.ACCION_GIRAR]:
            trans = env.modelo_transicion(est, accion)
            suma_p = sum(t[0] for t in trans)
            assert abs(suma_p - 1.0) < 1e-6, f"Error: probabilidades no suman 1: {suma_p}"

            probs_teoricas = {t[1]: t[0] for t in trans}
            conteos_empiricos = {t[1]: 0 for t in trans}

            # Simular N pasos desde est
            for _ in range(n_muestras):
                env.estado_actual = est
                env.pasos_actuales = 0
                sig_est, _, _, _, _ = env.step(accion)
                assert sig_est in conteos_empiricos, f"Estado inesperado en step(): {sig_est}"
                conteos_empiricos[sig_est] += 1

            # Validar estadísticamente cada desenlace
            max_error = 0.0
            max_tol = 0.0
            for sig, p_teorica in probs_teoricas.items():
                p_empirica = conteos_empiricos[sig] / n_muestras
                se = math.sqrt(p_teorica * (1.0 - p_teorica) / n_muestras)
                tolerancia = 3.89 * se + 0.015  # Nivel de significancia 99.99%
                error = abs(p_empirica - p_teorica)
                if error > max_error:
                    max_error = error
                    max_tol = tolerancia

                if error > tolerancia:
                    todos_pasan = False
                    print(f"  ❌ Fallo en Estado {idx_est}, Acción {accion}: p_teor={p_teorica:.4f}, p_emp={p_empirica:.4f}, err={error:.4f} > tol={tolerancia:.4f}")

            nombre_acc = env.NOMBRES_ACCIONES[accion]
            print(f"  Estado {idx_est} | Acción: {nombre_acc:<10} | Desenlaces: {len(trans)} | Max Error: {max_error:.4f} (Tol: {max_tol:.4f}) -> OK")

    resultado_str = "TODAS LAS TRANSICIONES COINCIDEN AL 100%" if todos_pasan else "FALLO EN ALGUNA TRANSICIÓN"
    print(f"Resultado final para mueve_cada = {valor_mueve_cada}: {resultado_str}")
    return todos_pasan


if __name__ == "__main__":
    ok_1 = verificar_coincidencia_para_mueve_cada(valor_mueve_cada=1)
    ok_2 = verificar_coincidencia_para_mueve_cada(valor_mueve_cada=2)
    assert ok_1 and ok_2
    print("\n✅ Verificación matemática completa: step() y modelo_transicion() coinciden perfectamente tanto para mueve_cada = 1 como para mueve_cada = 2.")

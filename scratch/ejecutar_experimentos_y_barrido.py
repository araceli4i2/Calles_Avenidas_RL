import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experimentos.runner import OrquestadorExperimentos

def main():
    print("Iniciando orquestador para prototipo_5x5...")
    orq = OrquestadorExperimentos(
        perfil="prototipo_5x5",
        ruta_base="resultados/runner_test_5x5",
        n_procesos=6,
    )

    print("\n" + "=" * 80)
    print("EJECUTANDO NIVEL 0 (Q-LEARNING, SARSA, MONTE CARLO - 3000 EP, 2 SEMILLAS)")
    print("CON LAS NUEVAS MÉTRICAS: subopt_v_s0 y v_pi_eps_s0")
    print("=" * 80)
    orq.ejecutar_protocolo_completo(
        niveles=["nivel0"],
        algoritmos=["qlearning", "sarsa", "montecarlo"],
        semillas=[0, 1],
        num_episodios_override=3000,
        evaluar_cada=500,
        partidas_evaluacion=100,
        forzar=True,
    )

if __name__ == "__main__":
    main()

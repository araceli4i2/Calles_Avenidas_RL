"""
Script principal de entrenamiento para la Fase 4 de Aprendizaje por Refuerzo.
Permite ejecutar y reanudar experimentos con los algoritmos:
- Monte Carlo (montecarlo)
- TD(0) de evaluación de política (td0)
- Q-Learning off-policy (qlearning)
- SARSA on-policy (sarsa)

Sintaxis:
    python entrenar.py --nivel nivel0 --algoritmo qlearning --semilla 0 --perfil prototipo_5x5
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union

# Asegurar raíz en sys.path
directorio_raiz = Path(__file__).resolve().parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np

from config import cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from metricas.registro import RegistroMetricas
from agentes import (
    AgenteMonteCarlo,
    AgenteTD0,
    AgenteQLearning,
    AgenteSARSA,
)


MAPA_ALGORITMOS = {
    "montecarlo": AgenteMonteCarlo,
    "monte_carlo": AgenteMonteCarlo,
    "td0": AgenteTD0,
    "td": AgenteTD0,
    "qlearning": AgenteQLearning,
    "q_learning": AgenteQLearning,
    "sarsa": AgenteSARSA,
}


def obtener_ruta_experimento(
    nivel: str,
    algoritmo: str,
    semilla: int,
    ruta_base: str = "resultados",
) -> Path:
    """Retorna el path estructurado resultados/<nivel>/<algoritmo>/seed<k>/."""
    # Normalizar nombre del algoritmo
    algo_norm = "montecarlo" if "monte" in algoritmo else (
        "td0" if "td" in algoritmo else (
            "qlearning" if "q" in algoritmo else "sarsa"
        )
    )
    return Path(ruta_base) / nivel / algo_norm / f"seed{semilla}"


def crear_agente(
    algoritmo: str,
    env: CallesAvenidasEnv,
    politica_fija_td: str = "codiciosa_simple",
) -> Any:
    """Instancia el agente correspondiente según el nombre del algoritmo."""
    algo_key = algoritmo.lower()
    if algo_key not in MAPA_ALGORITMOS:
        raise ValueError(
            f"Algoritmo '{algoritmo}' no reconocido. Opciones válidas: {list(MAPA_ALGORITMOS.keys())}"
        )

    clase_agente = MAPA_ALGORITMOS[algo_key]
    if clase_agente == AgenteTD0:
        return AgenteTD0(env, politica_fija=politica_fija_td)
    return clase_agente(env)


def entrenar_o_cargar(
    nivel: str = "nivel0",
    algoritmo: str = "qlearning",
    semilla: int = 0,
    perfil: Optional[str] = None,
    frecuencia_checkpoint: int = 500,
    forzar_reentrenamiento: bool = False,
    ruta_base: str = "resultados",
) -> Tuple[Any, RegistroMetricas, Dict[str, Any]]:
    """
    Función central de guardado y reanudación:
    - Si ya existe una corrida con el mismo hash, algoritmo y semilla COMPLETADA,
      se carga y no se reentrena.
    - Si no existe o está incompleta, entrena o reanuda desde checkpoint.
    """
    # 1. Cargar configuración y entorno
    cfg = cargar_config("reglas.yaml", perfil=perfil)
    env = CallesAvenidasEnv(config=cfg)

    # 2. Determinar número de episodios para el nivel
    episodios_cfg = cfg.experimento.episodios
    if hasattr(episodios_cfg, nivel):
        num_episodios = int(getattr(episodios_cfg, nivel))
    elif isinstance(episodios_cfg, dict) and nivel in episodios_cfg:
        num_episodios = int(episodios_cfg[nivel])
    else:
        # Fallback seguro
        num_episodios = 500 if perfil == "prototipo_5x5" else 30000

    # 3. Directorio de persistencia
    carpeta_exp = obtener_ruta_experimento(nivel, algoritmo, semilla, ruta_base=ruta_base)

    # 4. Crear instancia del agente
    agente = crear_agente(algoritmo, env)
    agente.fijar_semilla(semilla)

    # 5. Diccionario de configuración para config.json
    config_dict = {
        "hash_sha256": cfg.hash_sha256,
        "tag": "oficial-v4",
        "nivel": nivel,
        "algoritmo": algoritmo,
        "semilla": semilla,
        "perfil": perfil if perfil else "default",
        "tamano_tablero": env.tamano,
        "num_estados": env.num_estados,
        "num_acciones": env.num_acciones,
        "num_episodios": num_episodios,
        "hiperparametros": {
            "alpha": getattr(agente, "alpha", 0.1),
            "gamma": getattr(agente, "gamma", 0.95),
            "epsilon_inicio": getattr(agente, "epsilon_inicio", 1.0),
            "epsilon_min": getattr(agente, "epsilon_min", 0.05),
            "epsilon_decay": getattr(agente, "epsilon_decay", "por_episodio_exponencial"),
        },
    }

    # 6. Inicializar registro de métricas
    registro = RegistroMetricas(
        carpeta_destino=carpeta_exp,
        num_estados=env.num_estados,
        config_dict=config_dict,
        frecuencia_checkpoint=frecuencia_checkpoint,
    )

    # 7. Verificar si ya está completado
    if not forzar_reentrenamiento and registro.esta_completado():
        print(f"\n[CARGA] Corrida completada encontrada en {carpeta_exp}. Se omite reentrenamiento.")
        # Cargar los parámetros finales desde el snapshot final o checkpoint
        ruta_snap_final = registro.carpeta_snapshots / "snapshot_epfinal.npz"
        if ruta_snap_final.exists():
            agente.cargar(ruta_snap_final)
        elif (registro.carpeta_snapshots / f"snapshot_ep{num_episodios}.npz").exists():
            agente.cargar(registro.carpeta_snapshots / f"snapshot_ep{num_episodios}.npz")
        elif registro.ruta_checkpoint.exists():
            registro.cargar_checkpoint(agente)

        with open(registro.ruta_completado, "r", encoding="utf-8") as f:
            resumen = json.load(f)
        return agente, registro, resumen

    # 8. Entrenar (o reanudar desde checkpoint si existe)
    print(f"\n[ENTRENAMIENTO] Iniciando/reanudando {algoritmo} ({nivel}, semilla={semilla}) en {carpeta_exp}...")
    snapshots = getattr(cfg.experimento, "snapshots", [1, 50, 100, 500, "final"])

    resumen = agente.entrenar(
        num_episodios=num_episodios,
        registro=registro,
        snapshots=snapshots,
        replays=[1, 100, "final"],
        semilla_partida_base=semilla * 100_000,
    )

    print(f"[COMPLETADO] Entrenamiento finalizado con éxito en {carpeta_exp}.")
    return agente, registro, resumen


def parse_args():
    parser = argparse.ArgumentParser(description="Entrenamiento de agentes RL (Fase 4)")
    parser.add_argument(
        "--nivel",
        type=str,
        default="nivel0",
        help="Nivel de episodios configurado (nivel0, nivel1, nivel2)",
    )
    parser.add_argument(
        "--algoritmo",
        type=str,
        default="qlearning",
        choices=["qlearning", "sarsa", "montecarlo", "td0"],
        help="Algoritmo de RL a entrenar",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=0,
        help="Semilla aleatoria del experimento",
    )
    parser.add_argument(
        "--perfil",
        type=str,
        default=None,
        help="Perfil de configuración (ej. prototipo_5x5 o default)",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Forzar reentrenamiento aunque exista corrida completada",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    entrenar_o_cargar(
        nivel=args.nivel,
        algoritmo=args.algoritmo,
        semilla=args.semilla,
        perfil=args.perfil,
        forzar_reentrenamiento=args.forzar,
    )

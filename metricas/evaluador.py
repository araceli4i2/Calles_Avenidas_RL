"""
Módulo de evaluación empírica y comparación con la solución exacta de DP.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from entornos.calles_avenidas import CallesAvenidasEnv as EntornoCallesYAvenidas
from agentes.base import AgenteBase


class EvaluadorPolitica:
    """Evalúa el desempeño de políticas aprendidas y su concordancia con DP."""

    def __init__(self, entorno: EntornoCallesYAvenidas):
        self.entorno = entorno

    def evaluar_episodios(
        self,
        agente: AgenteBase,
        num_episodios: int = 50,
        semilla_base: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Ejecuta episodios en modo evaluación (greedy, sin exploración)
        y calcula métricas promedio de desempeño.
        """
        recompensas = []
        pasos = []
        victorias = 0
        derrotas = 0
        tiempos = 0

        for ep in range(num_episodios):
            semilla = (semilla_base + ep) if semilla_base is not None else None
            estado, _ = self.entorno.reset(seed=semilla)
            ep_recompensa = 0.0
            ep_pasos = 0
            terminado = False
            truncado = False

            while not (terminado or truncado):
                accion = agente.seleccionar_accion(estado, entrenamiento=False)
                estado, recompensa, terminado, truncado, info = self.entorno.step(accion)
                ep_recompensa += recompensa
                ep_pasos += 1

            recompensas.append(ep_recompensa)
            pasos.append(ep_pasos)
            if info["victoria"]:
                victorias += 1
            elif info["derrota"]:
                derrotas += 1
            elif info["truncado"]:
                tiempos += 1

        return {
            "recompensa_media": float(np.mean(recompensas)),
            "recompensa_std": float(np.std(recompensas)),
            "pasos_medio": float(np.mean(pasos)),
            "tasa_victoria": float(victorias / num_episodios),
            "tasa_derrota": float(derrotas / num_episodios),
            "tasa_tiempo": float(tiempos / num_episodios),
        }

    @staticmethod
    def comparar_con_dp(
        V_agente: np.ndarray,
        politica_agente: np.ndarray,
        V_dp: np.ndarray,
        politica_dp: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calcula la discrepancia cuantitativa respecto a la verdad fundamental de DP:
        RMSE, MAE y Porcentaje de concordancia de la política.
        """
        diff = V_agente - V_dp
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae = float(np.mean(np.abs(diff)))
        concordancia = float(np.mean(politica_agente == politica_dp) * 100.0)

        return {
            "rmse_vs_dp": rmse,
            "mae_vs_dp": mae,
            "concordancia_politica_pct": concordancia,
        }

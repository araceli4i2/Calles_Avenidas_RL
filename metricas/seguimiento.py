"""
Módulo de seguimiento y almacenamiento de métricas de entrenamiento.
Registra el desempeño episodio a episodio (retornos, pasos, errores TD,
tasas de victoria, discrepancia con DP) desde el inicio hasta el final.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json
import numpy as np


@dataclass
class RegistroEpisodio:
    episodio: int
    recompensa_total: float
    pasos: int
    resultado: str  # "queso", "gato", "tiempo"
    epsilon: float
    error_td_promedio: float = 0.0
    rmse_vs_dp: Optional[float] = None
    concordancia_dp: Optional[float] = None


class SeguimientoMetricas:
    """
    Gestiona y almacena el historial de métricas de aprendizaje de un agente.
    """

    def __init__(self, nombre_agente: str, ventana_media_movil: int = 50):
        self.nombre_agente = nombre_agente
        self.ventana_media_movil = ventana_media_movil
        self.historial: List[RegistroEpisodio] = []

    def registrar_episodio(
        self,
        episodio: int,
        recompensa_total: float,
        pasos: int,
        resultado: str,
        epsilon: float,
        error_td_promedio: float = 0.0,
        rmse_vs_dp: Optional[float] = None,
        concordancia_dp: Optional[float] = None,
    ) -> None:
        """Agrega el registro de un episodio concluido."""
        reg = RegistroEpisodio(
            episodio=episodio,
            recompensa_total=float(recompensa_total),
            pasos=int(pasos),
            resultado=str(resultado),
            epsilon=float(epsilon),
            error_td_promedio=float(error_td_promedio),
            rmse_vs_dp=float(rmse_vs_dp) if rmse_vs_dp is not None else None,
            concordancia_dp=float(concordancia_dp) if concordancia_dp is not None else None,
        )
        self.historial.append(reg)

    def obtener_recompensas(self) -> np.ndarray:
        return np.array([r.recompensa_total for r in self.historial])

    def obtener_pasos(self) -> np.ndarray:
        return np.array([r.pasos for r in self.historial])

    def obtener_errores_td(self) -> np.ndarray:
        return np.array([r.error_td_promedio for r in self.historial])

    def obtener_epsilons(self) -> np.ndarray:
        return np.array([r.epsilon for r in self.historial])

    def obtener_tasa_victorias(self) -> np.ndarray:
        """Calcula la media móvil de victorias (llegada al queso)."""
        victorias = np.array([1.0 if r.resultado == "queso" else 0.0 for r in self.historial])
        if len(victorias) == 0:
            return np.array([])
        return np.convolve(victorias, np.ones(self.ventana_media_movil) / self.ventana_media_movil, mode="same")

    def obtener_recompensas_suavizadas(self) -> np.ndarray:
        """Calcula la media móvil del retorno por episodio."""
        recompensas = self.obtener_recompensas()
        if len(recompensas) == 0:
            return np.array([])
        return np.convolve(recompensas, np.ones(self.ventana_media_movil) / self.ventana_media_movil, mode="same")

    def resumen(self) -> Dict[str, Any]:
        """Genera un diccionario con estadísticas agregadas del entrenamiento."""
        if not self.historial:
            return {"nombre": self.nombre_agente, "episodios": 0}

        rec = self.obtener_recompensas()
        pasos = self.obtener_pasos()
        ultimos = self.historial[-min(len(self.historial), self.ventana_media_movil):]

        victorias_ultimas = sum(1 for r in ultimos if r.resultado == "queso") / len(ultimos)
        derrotas_ultimas = sum(1 for r in ultimos if r.resultado == "gato") / len(ultimos)
        tiempos_ultimos = sum(1 for r in ultimos if r.resultado == "tiempo") / len(ultimos)

        return {
            "nombre": self.nombre_agente,
            "episodios_totales": len(self.historial),
            "recompensa_media_global": float(np.mean(rec)),
            "recompensa_media_final": float(np.mean([r.recompensa_total for r in ultimos])),
            "pasos_medio_global": float(np.mean(pasos)),
            "pasos_medio_final": float(np.mean([r.pasos for r in ultimos])),
            "tasa_victoria_final": float(victorias_ultimas),
            "tasa_derrota_final": float(derrotas_ultimas),
            "tasa_tiempo_final": float(tiempos_ultimos),
        }

    def exportar_json(self, ruta_archivo: str) -> None:
        """Exporta el historial completo de métricas a formato JSON."""
        datos = {
            "agente": self.nombre_agente,
            "resumen": self.resumen(),
            "episodios": [r.__dict__ for r in self.historial],
        }
        with open(ruta_archivo, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2, ensure_ascii=False)

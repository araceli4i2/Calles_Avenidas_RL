"""
Módulo de Q-Learning Off-Policy con exploración epsilon-greedy (Fase 4).
Actualización temporal paso a paso sobre el valor máximo de acciones válidas.
Manejo estricto de estados terminales y bootstrap en caso de truncamiento temporal.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .base import Agente
from metricas.registro import RegistroMetricas


class AgenteQLearning(Agente):
    """
    Agente Q-Learning (control off-policy) con política epsilon-greedy sobre acciones válidas.
    """

    def __init__(
        self,
        entorno: Any,
        gamma: Optional[float] = None,
        alpha: Optional[float] = None,
        epsilon_inicial: Optional[float] = None,
        epsilon_minimo: Optional[float] = None,
        epsilon_decaer: Optional[str] = None,
    ):
        super().__init__(entorno, nombre="Q_Learning")
        if gamma is not None:
            self.gamma = float(gamma)
        if alpha is not None:
            self.alpha = float(alpha)
        if epsilon_inicial is not None:
            self.epsilon_inicio = float(epsilon_inicial)
            self.epsilon = float(epsilon_inicial)
        if epsilon_minimo is not None:
            self.epsilon_min = float(epsilon_minimo)
        if epsilon_decaer is not None:
            self.epsilon_decay = str(epsilon_decaer)

        self.Q = np.zeros((self.num_estados, self.num_acciones), dtype=np.float64)

    def seleccionar_accion(self, estado: Any, entrenamiento: bool = True) -> int:
        """Selecciona acción según epsilon-greedy sobre acciones válidas."""
        return self.seleccionar_accion_eps_greedy(estado, self.Q, entrenamiento=entrenamiento)

    def obtener_V(self) -> np.ndarray:
        """Estima la función de valor de estado V(s) = max_{a in validas} Q(s, a)."""
        V = np.zeros(self.num_estados, dtype=np.float64)
        for s_idx in range(self.num_estados):
            val = self.obtener_acciones_validas(s_idx)
            if val:
                V[s_idx] = np.max(self.Q[s_idx, val])
        return V

    def obtener_politica(self) -> np.ndarray:
        """Devuelve la política codiciosa greedy pi(s) = argmax_{a in validas} Q(s, a)."""
        pol = np.zeros(self.num_estados, dtype=np.int32)
        for s_idx in range(self.num_estados):
            val = self.obtener_acciones_validas(s_idx)
            if val:
                sub_q = self.Q[s_idx, val]
                max_q = np.max(sub_q)
                candidatos = [val[i] for i in np.flatnonzero(sub_q == max_q)]
                pol[s_idx] = candidatos[0]
        return pol

    def entrenar(
        self,
        num_episodios: int,
        inicio_episodio: Optional[int] = None,
        total_episodios_decay: Optional[int] = None,
        registro: Optional[RegistroMetricas] = None,
        snapshots: Optional[List[Union[int, str]]] = None,
        replays: Optional[List[Union[int, str]]] = None,
        semilla_partida_base: int = 0,
        es_final: bool = True,
    ) -> Dict[str, Any]:
        """
        Ejecuta el ciclo de entrenamiento Q-Learning paso a paso.
        """
        if snapshots is None:
            snapshots = getattr(self.config.experimento, "snapshots", [1, 50, 100, 500, "final"])
        if replays is None:
            replays = [1, 100, "final"]

        ep_inicio = 1
        if inicio_episodio is not None:
            ep_inicio = inicio_episodio
        elif registro is not None:
            ep_reanudado = registro.cargar_checkpoint(self)
            if ep_reanudado > 0:
                ep_inicio = ep_reanudado + 1

        total_decay = total_episodios_decay if total_episodios_decay is not None else num_episodios

        for ep in range(ep_inicio, num_episodios + 1):
            self.actualizar_epsilon(ep, total_decay)

            semilla_ep = semilla_partida_base + ep
            obs, info = self.entorno.reset(seed=semilla_ep)

            terminado = False
            truncado = False

            momento_giros = []
            choques_ep = 0
            dist_min_gato = float("inf")
            recompensa_acumulada = 0.0
            recompensa_descontada = 0.0
            pasos_ep = 0
            errores_td_ep = []

            while not (terminado or truncado):
                s_idx = self.codificar_estado(obs)
                if registro is not None:
                    registro.registrar_visita(s_idx)

                dist_gato = getattr(obs, "distancia_al_gato", None)
                if dist_gato is None:
                    dist_gato = abs(obs.raton_fila - obs.gato_fila) + abs(obs.raton_col - obs.gato_col)
                if dist_gato < dist_min_gato:
                    dist_min_gato = dist_gato

                accion = self.seleccionar_accion(obs, entrenamiento=True)
                siguiente_obs, r, terminado, truncado, paso_info = self.entorno.step(accion)

                if paso_info.get("giro_usado", False):
                    dist_salida = abs(obs.raton_fila - self.entorno.salida[0]) + abs(obs.raton_col - self.entorno.salida[1])
                    momento_giros.append({
                        "paso": pasos_ep + 1,
                        "dist_gato": int(dist_gato),
                        "dist_salida": int(dist_salida),
                        "mapa": int(obs.mapa),
                    })
                if paso_info.get("choque", False):
                    choques_ep += 1

                recompensa_acumulada += r
                recompensa_descontada += (self.gamma ** pasos_ep) * r
                pasos_ep += 1

                s_sig_idx = self.codificar_estado(siguiente_obs)

                # Objetivo Q-Learning:
                # Si terminó: objetivo = r
                # Si truncado por tiempo: bootstrap sobre max_a' Q(s', a') con a' validas
                # Si continúa: objetivo = r + gamma * max_a' Q(s', a')
                if terminado:
                    objetivo = r
                else:
                    acciones_validas_sig = self.obtener_acciones_validas(siguiente_obs)
                    if acciones_validas_sig:
                        val_max_sig = np.max(self.Q[s_sig_idx, acciones_validas_sig])
                    else:
                        val_max_sig = np.max(self.Q[s_sig_idx])
                    objetivo = r + self.gamma * val_max_sig

                delta = objetivo - self.Q[s_idx, accion]
                self.Q[s_idx, accion] += self.alpha * delta
                errores_td_ep.append(abs(delta))

                obs = siguiente_obs

            error_td_medio = float(np.mean(errores_td_ep)) if errores_td_ep else 0.0
            resultado_str = paso_info.get("tipo_de_fin", "tiempo" if truncado else "salida")
            res_leg = "queso" if resultado_str == "salida" else ("gato" if resultado_str == "captura" else "tiempo")
            self.metricas.registrar_episodio(
                episodio=ep,
                recompensa_total=recompensa_acumulada,
                pasos=pasos_ep,
                resultado=res_leg,
                epsilon=self.epsilon,
                error_td_promedio=error_td_medio,
            )

            if registro is not None:
                registro.registrar_episodio(
                    episodio=ep,
                    recompensa=recompensa_acumulada,
                    recompensa_descontada=recompensa_descontada,
                    pasos=pasos_ep,
                    resultado=resultado_str,
                    epsilon=self.epsilon,
                    error_td_medio=error_td_medio,
                    giros_usados=len(momento_giros),
                    momento_giros=momento_giros,
                    choques=choques_ep,
                    dist_min_gato=int(dist_min_gato if dist_min_gato != float("inf") else 0),
                )

                if ep in snapshots:
                    registro.guardar_snapshot(episodio=ep, tabla_q=self.Q, epsilon=self.epsilon, politica=self.obtener_politica())

                if ep in replays:
                    registro.guardar_replay_greedy(self.entorno, self, episodio=ep)

                if ep % registro.frecuencia_checkpoint == 0:
                    registro.guardar_checkpoint(episodio=ep, agente=self)

        if registro is not None and es_final:
            if "final" in snapshots or num_episodios in snapshots:
                registro.guardar_snapshot(episodio="final", tabla_q=self.Q, epsilon=self.epsilon, politica=self.obtener_politica())
            if "final" in replays or num_episodios in replays:
                registro.guardar_replay_greedy(self.entorno, self, episodio="final")

            registro.marcar_completado({
                "algoritmo": self.nombre,
                "episodios_totales": num_episodios,
                "epsilon_final": self.epsilon,
                "V_medio_final": float(np.mean(self.obtener_V())),
            })

        return self.metricas

    def guardar(self, ruta: Union[str, Path]) -> None:
        """Persiste Q en .npz."""
        import pickle
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        datos = {"Q": self.Q, "epsilon": self.epsilon}
        if hasattr(self, "rng") and hasattr(self.rng, "bit_generator"):
            datos["rng_state"] = np.frombuffer(pickle.dumps(self.rng.bit_generator.state), dtype=np.uint8)
        np.savez_compressed(ruta, **datos)

    def cargar(self, ruta: Union[str, Path]) -> None:
        """Carga Q desde .npz."""
        import pickle
        data = np.load(ruta, allow_pickle=True)
        self.Q = data["Q"]
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"])
        if hasattr(self, "rng") and "rng_state" in data:
            self.rng.bit_generator.state = pickle.loads(data["rng_state"].tobytes())

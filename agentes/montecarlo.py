"""
Módulo de Control Monte Carlo Primera Visita con exploración epsilon-greedy (Fase 4).
Actualiza al final del episodio utilizando el retorno descontado.
Manejo estricto de terminación y bootstrap en truncamiento por tiempo.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .base import Agente
from metricas.registro import RegistroMetricas


class AgenteMonteCarlo(Agente):
    """
    Agente de Control Monte Carlo (primera visita) con política epsilon-greedy sobre acciones válidas.
    """

    def __init__(
        self,
        entorno: Any,
        gamma: Optional[float] = None,
        alpha: Optional[float] = None,
        epsilon_inicial: Optional[float] = None,
        epsilon_minimo: Optional[float] = None,
        epsilon_decaer: Optional[str] = None,
        mc_paso: Optional[str] = None,
    ):
        super().__init__(entorno, nombre="Monte_Carlo")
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

        self.mc_paso = (
            str(mc_paso)
            if mc_paso is not None
            else str(getattr(self.config.hiperparametros, "mc_paso", "promedio"))
        )

        # Tablas de valor acción-estado y conteo
        self.Q = np.zeros((self.num_estados, self.num_acciones), dtype=np.float64)
        self.N_sa = np.zeros((self.num_estados, self.num_acciones), dtype=np.int64)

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
        Ejecuta el ciclo de entrenamiento Monte Carlo de primera visita por episodios completos.
        """
        if snapshots is None:
            snapshots = getattr(self.config.experimento, "snapshots", [1, 50, 100, 500, "final"])
        if replays is None:
            replays = [1, 100, "final"]

        # Determinar si reanudar desde checkpoint
        ep_inicio = 1
        if inicio_episodio is not None:
            ep_inicio = inicio_episodio
        elif registro is not None:
            ep_reanudado = registro.cargar_checkpoint(self)
            if ep_reanudado > 0:
                ep_inicio = ep_reanudado + 1

        total_decay = total_episodios_decay if total_episodios_decay is not None else num_episodios

        for ep in range(ep_inicio, num_episodios + 1):
            # 1. Decaimiento de epsilon por episodio
            self.actualizar_epsilon(ep, total_decay)

            # 2. Generar trayectoria completa del episodio
            semilla_ep = semilla_partida_base + ep
            obs, info = self.entorno.reset(seed=semilla_ep)

            trayectoria: List[Tuple[int, int, float, Any, Dict[str, Any]]] = []
            terminado = False
            truncado = False

            momento_giros = []
            choques_ep = 0
            dist_min_gato = float("inf")
            recompensa_acumulada = 0.0
            recompensa_descontada = 0.0
            pasos_ep = 0

            while not (terminado or truncado):
                s_idx = self.codificar_estado(obs)
                if registro is not None:
                    registro.registrar_visita(s_idx)

                # Monitoreo de distancia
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

                trayectoria.append((s_idx, accion, r, siguiente_obs, paso_info))
                obs = siguiente_obs

            # 3. Actualización Monte Carlo (retrospectiva con retorno descontado G)
            # Manejo del estado final: si fue truncado por tiempo, se hace bootstrap sobre Q(s_T, a')
            G = 0.0
            if truncado:
                s_final_idx = self.codificar_estado(obs)
                val_acciones = self.obtener_acciones_validas(obs)
                if val_acciones:
                    G = float(np.max(self.Q[s_final_idx, val_acciones]))
                else:
                    G = float(np.max(self.Q[s_final_idx]))

            # Primera visita: buscar primera aparición de cada (s, a)
            pares_visitados = set()
            primera_visita_indices = {}
            for t, (s_i, a_i, _, _, _) in enumerate(trayectoria):
                if (s_i, a_i) not in pares_visitados:
                    pares_visitados.add((s_i, a_i))
                    primera_visita_indices[(s_i, a_i)] = t

            errores_td = []
            # Recorrido inverso para calcular retornos
            for t in reversed(range(len(trayectoria))):
                s_t, a_t, r_t, _, _ = trayectoria[t]
                G = r_t + self.gamma * G

                if primera_visita_indices.get((s_t, a_t)) == t:
                    self.N_sa[s_t, a_t] += 1
                    # Tasa de aprendizaje: promedio muestral (1/N) o constante (alpha)
                    if self.mc_paso == "promedio":
                        tasa = 1.0 / float(self.N_sa[s_t, a_t])
                    else:
                        tasa = self.alpha
                    error = G - self.Q[s_t, a_t]
                    self.Q[s_t, a_t] += tasa * error
                    errores_td.append(abs(error))

            error_td_medio = float(np.mean(errores_td)) if errores_td else 0.0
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

            # 4. Registro métrico episódico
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

                # Snapshots
                if ep in snapshots:
                    registro.guardar_snapshot(episodio=ep, tabla_q=self.Q, epsilon=self.epsilon, politica=self.obtener_politica())

                # Replays
                if ep in replays:
                    registro.guardar_replay_greedy(self.entorno, self, episodio=ep)

                # Checkpoints periódicos
                if ep % registro.frecuencia_checkpoint == 0:
                    registro.guardar_checkpoint(episodio=ep, agente=self)

        # Snapshot y Replay final
        if registro is not None and es_final:
            if "final" in snapshots or num_episodios in snapshots:
                registro.guardar_snapshot(episodio="final", tabla_q=self.Q, epsilon=self.epsilon, politica=self.obtener_politica())
            if "final" in replays or num_episodios in replays:
                registro.guardar_replay_greedy(self.entorno, self, episodio="final")

            registro.marcar_completado({
                "algoritmo": self.nombre,
                "episodios_totales": num_episodios,
                "epsilon_final": self.epsilon,
                "recompensa_final_estimada": float(np.mean(self.Q)),
            })

        return self.metricas

    def guardar(self, ruta: Union[str, Path]) -> None:
        """Persiste Q y visitas en .npz."""
        import pickle
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        datos = {"Q": self.Q, "N_sa": self.N_sa, "epsilon": self.epsilon}
        if hasattr(self, "rng") and hasattr(self.rng, "bit_generator"):
            datos["rng_state"] = np.frombuffer(pickle.dumps(self.rng.bit_generator.state), dtype=np.uint8)
        np.savez_compressed(ruta, **datos)

    def cargar(self, ruta: Union[str, Path]) -> None:
        """Carga parámetros del modelo desde .npz."""
        import pickle
        data = np.load(ruta, allow_pickle=True)
        self.Q = data["Q"]
        if "N_sa" in data:
            self.N_sa = data["N_sa"]
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"])
        if hasattr(self, "rng") and "rng_state" in data:
            self.rng.bit_generator.state = pickle.loads(data["rng_state"].tobytes())

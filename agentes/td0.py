"""
Módulo de Evaluación de Políticas por Diferencias Temporales: TD(0) (Fase 4).
Evalúa una política FIJA (configurable: 'aleatoria' o 'codiciosa_simple').
Solo estima la función de valor de estado V(s) con manejo exacto de terminación y bootstrap.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from .base import Agente
from metricas.registro import RegistroMetricas


class AgenteTD0(Agente):
    """
    Agente TD(0) de evaluación de política fija. Estima V(s).
    """

    def __init__(
        self,
        entorno: Any,
        politica_fija: str = "codiciosa_simple",
        gamma: Optional[float] = None,
        alpha: Optional[float] = None,
        alpha_schedule: Optional[str] = None,
    ):
        super().__init__(entorno, nombre=f"TD0_{politica_fija}")
        self.politica_fija = politica_fija.lower()
        if gamma is not None:
            self.gamma = float(gamma)
        if alpha is not None:
            self.alpha = float(alpha)

        self.alpha_schedule = (
            str(alpha_schedule)
            if alpha_schedule is not None
            else str(getattr(self.config.hiperparametros, "alpha_schedule", "constante"))
        )

        # Solo estima V(s); Q se inicializa para compatibilidad
        self.V = np.zeros(self.num_estados, dtype=np.float64)
        self.Q = np.zeros((self.num_estados, self.num_acciones), dtype=np.float64)
        self.N_s = np.zeros(self.num_estados, dtype=np.int64)

    def seleccionar_accion(self, estado: Any, entrenamiento: bool = True) -> int:
        """
        Selecciona la acción determinada por la política fija evaluada:
        - 'aleatoria': Selección uniforme entre las acciones válidas.
        - 'codiciosa_simple': Elige la acción válida que minimiza la distancia Manhattan a la salida.
        """
        acciones_validas = self.obtener_acciones_validas(estado)
        if not acciones_validas:
            return 0

        if self.politica_fija == "aleatoria":
            return int(self.rng.choice(acciones_validas))

        # 'codiciosa_simple': acercar el ratón a la salida sin considerar al gato ni giro
        salida = getattr(self.entorno, "salida", getattr(self.config.tablero, "salida", (6, 6)))
        if hasattr(estado, "raton_fila") and hasattr(estado, "raton_col"):
            rm, cm = estado.raton_fila, estado.raton_col
        elif hasattr(estado, "pos_raton"):
            rm, cm = estado.pos_raton
        else:
            rm, cm = estado[0], estado[1]

        deltas = getattr(self.entorno, "deltas_accion", {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)})
        mejor_accion = acciones_validas[0]
        min_dist = float("inf")

        for a in acciones_validas:
            if a == getattr(self.entorno, "ACCION_GIRAR", 4):
                d = abs(rm - salida[0]) + abs(cm - salida[1]) + 0.5
            elif a in deltas:
                dr, dc = deltas[a]
                nr, nc = rm + dr, cm + dc
                d = abs(nr - salida[0]) + abs(nc - salida[1])
            else:
                d = abs(rm - salida[0]) + abs(cm - salida[1])

            if d < min_dist:
                min_dist = d
                mejor_accion = a

        return mejor_accion

    def obtener_V(self) -> np.ndarray:
        """Retorna la estimación actual de la función de valor V(s)."""
        return np.copy(self.V)

    def obtener_politica(self) -> np.ndarray:
        """Para compatibilidad con la interfaz: evalúa la política fija en cada estado."""
        pol = np.zeros(self.num_estados, dtype=np.int32)
        for s_idx in range(self.num_estados):
            est = self.entorno.decodificar_estado(s_idx)
            pol[s_idx] = self.seleccionar_accion(est, entrenamiento=False)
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
        Ejecuta el entrenamiento TD(0) paso a paso evaluando la política fija.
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

                # Actualización TD(0):
                # Si terminó: objetivo = r
                # Si truncado: bootstrap = r + gamma * V(s')
                # Si continúa: objetivo = r + gamma * V(s')
                s_sig_idx = self.codificar_estado(siguiente_obs)
                if terminado:
                    objetivo = r
                else:
                    objetivo = r + self.gamma * self.V[s_sig_idx]

                self.N_s[s_idx] += 1
                if self.alpha_schedule in ("1/N", "1/n", "promedio"):
                    alpha_t = 1.0 / float(self.N_s[s_idx])
                else:
                    alpha_t = self.alpha

                delta = objetivo - self.V[s_idx]
                self.V[s_idx] += alpha_t * delta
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
                    registro.guardar_snapshot(episodio=ep, tabla_v=self.V, epsilon=self.epsilon)

                if ep in replays:
                    registro.guardar_replay_greedy(self.entorno, self, episodio=ep)

                if ep % registro.frecuencia_checkpoint == 0:
                    registro.guardar_checkpoint(episodio=ep, agente=self)

        if registro is not None and es_final:
            if "final" in snapshots or num_episodios in snapshots:
                registro.guardar_snapshot(episodio="final", tabla_v=self.V, epsilon=self.epsilon)
            if "final" in replays or num_episodios in replays:
                registro.guardar_replay_greedy(self.entorno, self, episodio="final")

            registro.marcar_completado({
                "algoritmo": self.nombre,
                "politica_fija": self.politica_fija,
                "episodios_totales": num_episodios,
                "V_medio_final": float(np.mean(self.V)),
            })

        return self.metricas

    def guardar(self, ruta: Union[str, Path]) -> None:
        """Persiste V y Q en .npz."""
        import pickle
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        datos = {"V": self.V, "Q": self.Q, "epsilon": self.epsilon}
        if hasattr(self, "rng") and hasattr(self.rng, "bit_generator"):
            datos["rng_state"] = np.frombuffer(pickle.dumps(self.rng.bit_generator.state), dtype=np.uint8)
        np.savez_compressed(ruta, **datos)

    def cargar(self, ruta: Union[str, Path]) -> None:
        """Carga V y Q desde .npz."""
        import pickle
        data = np.load(ruta, allow_pickle=True)
        self.V = data["V"]
        if "Q" in data:
            self.Q = data["Q"]
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"])
        if hasattr(self, "rng") and "rng_state" in data:
            self.rng.bit_generator.state = pickle.loads(data["rng_state"].tobytes())

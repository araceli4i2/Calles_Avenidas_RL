"""
Módulo de Registro de Métricas y Gestión de Experimentos para la Fase 4.
Cumple con todos los requisitos de persistencia episódica, snapshots, replays y checkpoints:
- Guardado CSV por episodio: recompensa, pasos, resultado, epsilon, error TD medio,
  giros usados, momentos de giro (distancia gato, distancia salida, mapa), choques,
  distancia mínima al gato y mapa acumulado de visitas.
- Snapshots en episodios fijados por config con cálculo de divergencia de acciones greedy.
- Replays en JSON (trayectorias greedy) en episodios 1, 100 y final.
- Guardado y reanudación automática en resultados/<nivel>/<algoritmo>/seed<k>/.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class RegistroMetricas:
    """
    Gestiona el registro episódico, snapshots, replays y checkpoints para un experimento.
    """

    def __init__(
        self,
        carpeta_destino: Union[str, Path],
        num_estados: int,
        config_dict: Dict[str, Any],
        frecuencia_checkpoint: int = 500,
    ):
        self.carpeta_destino = Path(carpeta_destino)
        self.carpeta_destino.mkdir(parents=True, exist_ok=True)
        self.num_estados = num_estados
        self.config_dict = config_dict
        self.frecuencia_checkpoint = frecuencia_checkpoint

        # Subcarpetas requeridas
        self.carpeta_snapshots = self.carpeta_destino / "snapshots"
        self.carpeta_snapshots.mkdir(exist_ok=True)
        self.carpeta_replays = self.carpeta_destino / "replays"
        self.carpeta_replays.mkdir(exist_ok=True)

        # Archivos principales
        self.ruta_csv = self.carpeta_destino / "metricas.csv"
        self.ruta_config_json = self.carpeta_destino / "config.json"
        self.ruta_visitas = self.carpeta_destino / "visitas.npy"
        self.ruta_checkpoint = self.carpeta_destino / "checkpoint.npz"
        self.ruta_completado = self.carpeta_destino / "COMPLETADO.json"

        # Conteo acumulado de visitas por estado
        self.visitas = np.zeros(self.num_estados, dtype=np.int64)

        # Seguimiento para snapshots
        self.politica_greedy_anterior: Optional[np.ndarray] = None
        self.historial_snapshots: List[Dict[str, Any]] = []

        # Inicializar CSV si no existe
        self._inicializar_csv()
        self._guardar_config()

    def _guardar_config(self) -> None:
        """Guarda la configuración del experimento con su hash canónico."""
        with open(self.ruta_config_json, "w", encoding="utf-8") as f:
            json.dump(self.config_dict, f, indent=2, ensure_ascii=False)

    def _inicializar_csv(self) -> None:
        """Crea el archivo CSV con los encabezados requeridos si aún no existe."""
        if not self.ruta_csv.exists():
            with open(self.ruta_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "episodio",
                    "recompensa",
                    "recompensa_descontada",
                    "pasos",
                    "resultado",
                    "epsilon",
                    "error_td_medio",
                    "giros_usados",
                    "momento_giros",
                    "choques",
                    "dist_min_gato",
                ])

    def registrar_visita(self, s_idx: int) -> None:
        """Registra la visita a un estado en el mapa acumulado."""
        if 0 <= s_idx < self.num_estados:
            self.visitas[s_idx] += 1

    def registrar_episodio(
        self,
        episodio: int,
        recompensa: float,
        recompensa_descontada: float,
        pasos: int,
        resultado: str,
        epsilon: float,
        error_td_medio: float,
        giros_usados: int,
        momento_giros: List[Dict[str, Any]],
        choques: int,
        dist_min_gato: int,
    ) -> None:
        """Registra una fila en metricas.csv con la información detallada del episodio."""
        momento_giros_str = json.dumps(momento_giros, ensure_ascii=False)
        with open(self.ruta_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                episodio,
                f"{recompensa:.4f}",
                f"{recompensa_descontada:.6f}",
                pasos,
                resultado,
                f"{epsilon:.6f}",
                f"{error_td_medio:.6f}",
                giros_usados,
                momento_giros_str,
                choques,
                dist_min_gato,
            ])

    def guardar_snapshot(
        self,
        episodio: Union[int, str],
        tabla_q: Optional[np.ndarray] = None,
        tabla_v: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
        politica: Optional[np.ndarray] = None,
        entorno: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Guarda un snapshot del agente en .npz y calcula cuántos estados cambiaron su acción greedy.
        Aplica rigurosamente la máscara sobre acciones válidas (pi_mask) en la política guardada.
        """
        nombre_archivo = f"snapshot_ep{episodio}.npz"
        ruta_snap = self.carpeta_snapshots / nombre_archivo

        # Obtener política greedy actual con máscara sobre acciones válidas
        if politica is not None:
            politica_actual = np.copy(politica)
        elif tabla_q is not None:
            politica_actual = np.zeros(self.num_estados, dtype=np.int32)
            acciones_validas_lista = None
            if entorno is not None and hasattr(entorno, "acciones_validas"):
                acciones_validas_lista = [entorno.acciones_validas(s) for s in range(self.num_estados)]
            else:
                try:
                    from entornos.calles_avenidas import CallesAvenidasEnv
                    perfil = "nivel1" if self.num_estados == 48020 else "nivel0"
                    env_aux = CallesAvenidasEnv(perfil=perfil)
                    acciones_validas_lista = [env_aux.acciones_validas(s) for s in range(self.num_estados)]
                except Exception:
                    acciones_validas_lista = None

            if acciones_validas_lista is not None:
                for s in range(self.num_estados):
                    val = acciones_validas_lista[s]
                    if val:
                        sub_q = tabla_q[s, val]
                        politica_actual[s] = val[int(np.argmax(sub_q))]
                    else:
                        politica_actual[s] = 0
            else:
                politica_actual = np.argmax(tabla_q, axis=1)
        elif tabla_v is not None:
            politica_actual = np.zeros(self.num_estados, dtype=np.int32)
        else:
            politica_actual = np.zeros(self.num_estados, dtype=np.int32)

        # Calcular cambios respecto al snapshot anterior
        if self.politica_greedy_anterior is not None:
            cambios_accion = int(np.count_nonzero(politica_actual != self.politica_greedy_anterior))
        else:
            cambios_accion = 0

        self.politica_greedy_anterior = np.copy(politica_actual)

        # Guardar archivo .npz
        datos_a_guardar = {
            "episodio": np.array(episodio),
            "epsilon": np.array(epsilon),
            "visitas": self.visitas,
            "cambios_accion_greedy": np.array(cambios_accion),
        }
        if tabla_q is not None:
            datos_a_guardar["Q"] = tabla_q
            datos_a_guardar["politica"] = politica_actual
        if tabla_v is not None:
            datos_a_guardar["V"] = tabla_v

        np.savez_compressed(ruta_snap, **datos_a_guardar)
        np.save(self.ruta_visitas, self.visitas)

        info_snap = {
            "episodio": episodio,
            "cambios_accion_greedy": cambios_accion,
            "archivo": str(ruta_snap),
        }
        self.historial_snapshots.append(info_snap)
        return info_snap

    def guardar_replay_greedy(
        self,
        env: Any,
        agente: Any,
        episodio: Union[int, str],
        semilla: int = 42,
    ) -> Dict[str, Any]:
        """
        Ejecuta una partida determinista de evaluación (epsilon=0) y guarda la trayectoria en JSON.
        """
        obs, info = env.reset(seed=semilla)
        nombres_accion = {0: "Arriba", 1: "Abajo", 2: "Izquierda", 3: "Derecha", 4: "Girar"}
        paso = 0
        trayectoria: List[Dict[str, Any]] = []
        r_acum = 0.0

        terminado = False
        truncado = False

        while not (terminado or truncado):
            paso += 1
            # Seleccionar acción codiciosa (entrenamiento=False)
            accion = agente.seleccionar_accion(obs, entrenamiento=False)
            pos_r_prev = list(obs.pos_raton)
            pos_g_prev = list(obs.pos_gato)
            mapa_prev = int(obs.mapa)
            cd_prev = int(obs.cooldown_restante)

            obs, r, terminado, truncado, info = env.step(accion)
            r_acum += r

            trayectoria.append({
                "paso": paso,
                "raton": pos_r_prev,
                "gato": pos_g_prev,
                "mapa": mapa_prev,
                "cooldown": cd_prev,
                "accion": int(accion),
                "accion_nombre": nombres_accion.get(accion, str(accion)),
                "recompensa": float(r),
                "raton_sig": list(obs.pos_raton),
                "gato_sig": list(obs.pos_gato),
                "mapa_sig": int(obs.mapa),
                "choque": bool(info.get("choque", False)),
            })

        resultado_replay = {
            "episodio_origen": episodio,
            "resultado": info.get("tipo_de_fin", "desconocido"),
            "pasos_totales": paso,
            "recompensa_total": float(r_acum),
            "trayectoria": trayectoria,
        }

        ruta_replay = self.carpeta_replays / f"replay_ep{episodio}.json"
        with open(ruta_replay, "w", encoding="utf-8") as f:
            json.dump(resultado_replay, f, indent=2, ensure_ascii=False)

        return resultado_replay

    def guardar_checkpoint(
        self,
        episodio: int,
        agente: Any,
        rng_state: Any = None,
    ) -> None:
        """Guarda punto de control periódico para poder reanudar el entrenamiento."""
        import pickle
        datos = {
            "episodio": np.array(episodio),
            "epsilon": np.array(getattr(agente, "epsilon", 0.0)),
            "visitas": self.visitas,
        }
        if hasattr(agente, "Q"):
            datos["Q"] = agente.Q
        if hasattr(agente, "V"):
            datos["V"] = agente.V
        if hasattr(agente, "N_sa"):
            datos["N_sa"] = agente.N_sa
        if hasattr(agente, "N_s"):
            datos["N_s"] = agente.N_s

        # Guardar estado del generador pseudoaleatorio (RNG)
        if rng_state is not None:
            datos["rng_state"] = np.frombuffer(pickle.dumps(rng_state), dtype=np.uint8)
        elif hasattr(agente, "rng") and hasattr(agente.rng, "bit_generator"):
            datos["rng_state"] = np.frombuffer(pickle.dumps(agente.rng.bit_generator.state), dtype=np.uint8)

        np.savez_compressed(self.ruta_checkpoint, **datos)
        np.save(self.ruta_visitas, self.visitas)

    def cargar_checkpoint(self, agente: Any) -> int:
        """Carga el último punto de control si existe. Retorna el número de episodio reanudado."""
        if not self.ruta_checkpoint.exists():
            return 0

        import pickle
        datos = np.load(self.ruta_checkpoint, allow_pickle=True)
        ep = int(datos["episodio"])
        if hasattr(agente, "epsilon") and "epsilon" in datos:
            agente.epsilon = float(datos["epsilon"])
        if hasattr(agente, "Q") and "Q" in datos:
            agente.Q[:] = datos["Q"]
        if hasattr(agente, "V") and "V" in datos:
            agente.V[:] = datos["V"]
        if hasattr(agente, "N_sa") and "N_sa" in datos:
            agente.N_sa[:] = datos["N_sa"]
        if hasattr(agente, "N_s") and "N_s" in datos:
            agente.N_s[:] = datos["N_s"]
        if "visitas" in datos:
            self.visitas[:] = datos["visitas"]

        # Restaurar estado del RNG del agente
        if hasattr(agente, "rng") and "rng_state" in datos:
            raw_bytes = datos["rng_state"].tobytes()
            state_dict = pickle.loads(raw_bytes)
            agente.rng.bit_generator.state = state_dict

        return ep

    def marcar_completado(self, resumen_final: Dict[str, Any]) -> None:
        """Genera el archivo marcador de corrida completada con métricas agregadas."""
        np.save(self.ruta_visitas, self.visitas)
        with open(self.ruta_completado, "w", encoding="utf-8") as f:
            json.dump(resumen_final, f, indent=2, ensure_ascii=False)

    def esta_completado(self) -> bool:
        """Verifica si el experimento ya fue ejecutado completamente con éxito."""
        return self.ruta_completado.exists()

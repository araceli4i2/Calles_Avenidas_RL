"""
Módulo del Orquestador de Experimentos y Evaluaciones (Fase 5).
Ejecuta el protocolo experimental completo definido en reglas.yaml:
- Multi-nivel (nivel0, nivel1, nivel2) x 5 algoritmos (MC, Q-Learning, SARSA, TD0_codiciosa, TD0_aleatoria) x 10 semillas.
- Evaluación periódica cada 'evaluar_cada' episodios sobre 'partidas_evaluacion' con epsilon=0
  y semillas independientes de evaluación.
- Comparación contra solución analítica de DP (norma inf, RMSE y concordancia greedy).
- Paralelización configurable con multiprocessing y estimación de tiempo restante (ETA).
- Barrido de sensibilidad de hiperparámetros (alpha, gamma, epsilon_decay).
- Estimación empírica de tiempo para el entorno oficial 7x7.
"""

import argparse
import copy
import csv
import datetime
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Asegurar raíz en sys.path
directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import numpy as np

from config import ReglasConfig, cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv
from metricas.registro import RegistroMetricas
from agentes.dp import iteracion_valor, evaluacion_politica, cargar_referencia_dp, construir_matrices_transicion_sparse
from agentes.qlearning import AgenteQLearning
from agentes.sarsa import AgenteSARSA
from agentes.montecarlo import AgenteMonteCarlo
from agentes.td0 import AgenteTD0


ALGORITMOS_OFICIALES = [
    "qlearning",
    "sarsa",
    "montecarlo",
    "td0_codiciosa",
    "td0_aleatoria",
]


def instanciar_agente_por_nombre(nombre_algo: str, env: CallesAvenidasEnv, **kwargs) -> Any:
    """Instancia el agente correspondiente soportando variantes de TD0 y control."""
    algo = nombre_algo.lower()
    kw = kwargs.copy()
    if "epsilon_decay" in kw:
        kw["epsilon_decaer"] = kw.pop("epsilon_decay")

    if algo == "qlearning":
        kw.pop("mc_paso", None)
        return AgenteQLearning(env, **kw)
    elif algo == "sarsa":
        kw.pop("mc_paso", None)
        return AgenteSARSA(env, **kw)
    elif algo in ("montecarlo", "mc"):
        return AgenteMonteCarlo(env, **kw)
    elif "td0" in algo or "td" in algo:
        pol_fija = "aleatoria" if "aleatoria" in algo else "codiciosa_simple"
        kw_td0 = {k: v for k, v in kw.items() if k in ("alpha", "gamma", "config", "alpha_schedule")}
        return AgenteTD0(env, politica_fija=pol_fija, **kw_td0)
    else:
        raise ValueError(f"Algoritmo desconocido: {nombre_algo}")


def evaluar_desempeno_agente(
    env: CallesAvenidasEnv,
    agente: Any,
    num_partidas: int = 100,
    semilla_base: int = 999_000,
    V_ref: Optional[np.ndarray] = None,
    pol_ref: Optional[np.ndarray] = None,
    visitas: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evalúa al agente en modo codicioso determinista (epsilon=0) sobre 'num_partidas'
    utilizando semillas distintas a las de entrenamiento.
    Calcula métricas de juego y divergencia analítica frente a DP:
    (a) global en todo el espacio,
    (b) ponderada por frecuencia de visitas empíricas,
    (c) restringida a estados con >= 10 visitas,
    y error puntual |V(s0) - V*(s0)|.
    """
    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_lista = []
    giros_lista = []
    recompensas_lista = []

    es_td0 = "td" in str(agente.__class__).lower()

    if es_td0:
        tasa_salida = None
        tasa_captura = None
        tasa_tiempo = None
        rec_media = None
        pasos_medios = None
        giros_medios = None
    else:
        for ep in range(num_partidas):
            seed_eval = semilla_base + ep * 13
            obs, info = env.reset(seed=seed_eval)
            term, trunc = False, False
            r_acum = 0.0
            giros_ep = 0

            while not (term or trunc):
                accion = agente.seleccionar_accion(obs, entrenamiento=False)
                obs, r, term, trunc, info = env.step(accion)
                r_acum += r
                if info.get("giro_usado", False):
                    giros_ep += 1

            conteo[info.get("tipo_de_fin", "tiempo_agotado" if trunc else "salida")] += 1
            pasos_lista.append(info.get("pasos", 0))
            giros_lista.append(giros_ep)
            recompensas_lista.append(r_acum)

        # Métricas de juego
        tasa_salida = (conteo["salida"] / num_partidas) * 100.0
        tasa_captura = (conteo["captura"] / num_partidas) * 100.0
        tasa_tiempo = (conteo["tiempo_agotado"] / num_partidas) * 100.0
        rec_media = float(np.mean(recompensas_lista))
        pasos_medios = float(np.mean(pasos_lista))
        giros_medios = float(np.mean(giros_lista))

    # Métricas analíticas vs DP
    V_agente = agente.obtener_V()
    norm_inf_v = None
    rmse_v = None
    concordancia_greedy = None
    diff_v_s0 = None
    rmse_v_pond = None
    concordancia_greedy_pond = None
    norm_inf_v_v10 = None
    rmse_v_v10 = None
    concordancia_greedy_v10 = None
    subopt_v_s0 = None
    v_pi_eps_s0 = None
    acciones_suicidas_pct = None

    s0_idx = env.codificar_estado(((0, 0), env.config.tablero.inicio_gato, 0, 0))

    if es_td0:
        gamma_eval = float(getattr(env.config.hiperparametros, "gamma", 0.95))
        if not hasattr(env, "_cached_matrices_sparse") or env._cached_matrices_sparse is None:
            ms_c, rec_c, _ = construir_matrices_transicion_sparse(env)
            env._cached_matrices_sparse = ms_c
            env._cached_rec_sparse = rec_c
        ms_c = env._cached_matrices_sparse
        rec_c = env._cached_rec_sparse

        pol_td0 = agente.obtener_politica()
        V_pi_target = evaluacion_politica(
            env, pol_td0, gamma=gamma_eval, matrices_sparse=ms_c, recompensas_esperadas=rec_c
        )
        diff_v = V_agente - V_pi_target
        norm_inf_v = float(np.max(np.abs(diff_v)))
        rmse_v = float(np.sqrt(np.mean(diff_v ** 2)))
        diff_v_s0 = float(abs(V_agente[s0_idx] - V_pi_target[s0_idx]))

        if visitas is not None:
            sum_vis = float(np.sum(visitas))
            if sum_vis > 0:
                p_vis = visitas / sum_vis
                rmse_v_pond = float(np.sqrt(np.sum(p_vis * (diff_v ** 2))))

            mask_v10 = visitas >= 10
            if np.any(mask_v10):
                norm_inf_v_v10 = float(np.max(np.abs(diff_v[mask_v10])))
                rmse_v_v10 = float(np.sqrt(np.mean(diff_v[mask_v10] ** 2)))
    else:
        if V_ref is not None:
            diff_v = V_agente - V_ref
            norm_inf_v = float(np.max(np.abs(diff_v)))
            rmse_v = float(np.sqrt(np.mean(diff_v ** 2)))
            diff_v_s0 = float(abs(V_agente[s0_idx] - V_ref[s0_idx]))

            if visitas is not None:
                sum_vis = float(np.sum(visitas))
                if sum_vis > 0:
                    p_vis = visitas / sum_vis
                    rmse_v_pond = float(np.sqrt(np.sum(p_vis * (diff_v ** 2))))

                mask_v10 = visitas >= 10
                if np.any(mask_v10):
                    norm_inf_v_v10 = float(np.max(np.abs(diff_v[mask_v10])))
                    rmse_v_v10 = float(np.sqrt(np.mean(diff_v[mask_v10] ** 2)))

        if pol_ref is not None:
            pol_agente = agente.obtener_politica()
            concordancia_greedy = float(np.mean(pol_agente == pol_ref) * 100.0)

            if visitas is not None:
                sum_vis = float(np.sum(visitas))
                if sum_vis > 0:
                    p_vis = visitas / sum_vis
                    concordancia_greedy_pond = float(np.sum(p_vis * (pol_agente == pol_ref)) * 100.0)

                mask_v10 = visitas >= 10
                if np.any(mask_v10):
                    concordancia_greedy_v10 = float(np.mean(pol_agente[mask_v10] == pol_ref[mask_v10]) * 100.0)

            # Métrica V*(s0) - V^pi_agente(s0) mediante evaluación analítica exacta
            if V_ref is not None:
                gamma_eval = float(getattr(env.config.hiperparametros, "gamma", 0.95))
                if not hasattr(env, "_cached_matrices_sparse") or env._cached_matrices_sparse is None:
                    ms_c, rec_c, _ = construir_matrices_transicion_sparse(env)
                    env._cached_matrices_sparse = ms_c
                    env._cached_rec_sparse = rec_c
                ms_c = env._cached_matrices_sparse
                rec_c = env._cached_rec_sparse

                V_pi_agente = evaluacion_politica(
                    env, pol_agente, gamma=gamma_eval, matrices_sparse=ms_c, recompensas_esperadas=rec_c
                )
                subopt_v_s0 = float(V_ref[s0_idx] - V_pi_agente[s0_idx])

                # Para SARSA: evaluar analíticamente también el valor bajo su política epsilon-greedy final
                if hasattr(agente, "epsilon") and "sarsa" in str(agente.__class__).lower():
                    eps_val = float(agente.epsilon)
                    pol_eps = np.zeros((env.num_estados, env.num_acciones), dtype=np.float64)
                    for s_i in range(env.num_estados):
                        val_acc = env.acciones_validas(s_i)
                        m_val = len(val_acc)
                        a_greedy = pol_agente[s_i]
                        for a_val in val_acc:
                            pol_eps[s_i, a_val] = eps_val / m_val
                        if a_greedy in val_acc:
                            pol_eps[s_i, a_greedy] += (1.0 - eps_val)
                        else:
                            for a_val in val_acc:
                                pol_eps[s_i, a_val] = 1.0 / m_val

                    V_pi_eps = evaluacion_politica(
                        env, pol_eps, gamma=gamma_eval, matrices_sparse=ms_c, recompensas_esperadas=rec_c
                    )
                    v_pi_eps_s0 = float(V_pi_eps[s0_idx])

            # Acciones suicidas: % de estados visitados donde la acción codiciosa lleva a captura inmediata
            # habiendo al menos una alternativa segura disponible
            if visitas is not None:
                mask_vis = visitas > 0
                if np.any(mask_vis):
                    estados_vis = np.where(mask_vis)[0]
                    suicidas_count = 0
                    r_captura = env.config.recompensas.captura
                    for s_idx_v in estados_vis:
                        val_acc = env.acciones_validas(s_idx_v)
                        if len(val_acc) <= 1:
                            continue
                        a_elegida = pol_agente[s_idx_v]
                        dist_elegida = env.modelo_transicion(s_idx_v, a_elegida)
                        lleva_captura = any(prob > 0 and done and r == r_captura for prob, _, r, done in dist_elegida)
                        if not lleva_captura:
                            continue
                        tiene_alternativa_segura = False
                        for a_alt in val_acc:
                            if a_alt == a_elegida:
                                continue
                            dist_alt = env.modelo_transicion(s_idx_v, a_alt)
                            alt_es_segura = not any(prob > 0 and done and r == r_captura for prob, _, r, done in dist_alt)
                            if alt_es_segura:
                                tiene_alternativa_segura = True
                                break
                        if tiene_alternativa_segura:
                            suicidas_count += 1
                    acciones_suicidas_pct = float((suicidas_count / len(estados_vis)) * 100.0)

    return {
        "tasa_salida": tasa_salida,
        "tasa_captura": tasa_captura,
        "tasa_tiempo": tasa_tiempo,
        "recompensa_media": rec_media,
        "pasos_medios": pasos_medios,
        "giros_medios": giros_medios,
        "diff_v_s0": diff_v_s0,
        "norm_inf_v": norm_inf_v,
        "rmse_v": rmse_v,
        "concordancia_greedy_pct": concordancia_greedy,
        "rmse_v_pond": rmse_v_pond,
        "concordancia_greedy_pond_pct": concordancia_greedy_pond,
        "norm_inf_v_v10": norm_inf_v_v10,
        "rmse_v_v10": rmse_v_v10,
        "concordancia_greedy_v10_pct": concordancia_greedy_v10,
        "subopt_v_s0": subopt_v_s0,
        "v_pi_eps_s0": v_pi_eps_s0,
        "acciones_suicidas_pct": acciones_suicidas_pct,
    }


def ejecutar_entrenamiento_con_evaluaciones(
    env: CallesAvenidasEnv,
    nombre_algo: str,
    nivel: str,
    semilla: int,
    num_episodios: int,
    evaluar_cada: int,
    partidas_evaluacion: int,
    ruta_base: str = "resultados",
    V_ref: Optional[np.ndarray] = None,
    pol_ref: Optional[np.ndarray] = None,
    hiperparametros_extra: Optional[Dict[str, Any]] = None,
    frecuencia_checkpoint: int = 500,
    forzar: bool = False,
    tag: str = "oficial-v4",
) -> Dict[str, Any]:
    """
    Ejecuta el ciclo de entrenamiento completo de un agente registrando episodios en CSV
    y evaluaciones periódicas cada 'evaluar_cada' episodios en evaluaciones.csv.
    """
    t0_corrida = time.time()
    algo_slug = nombre_algo.lower()
    carpeta_exp = Path(ruta_base) / nivel / algo_slug / f"seed{semilla}"
    carpeta_exp.mkdir(parents=True, exist_ok=True)

    ruta_evaluaciones_csv = carpeta_exp / "evaluaciones.csv"
    ruta_completado = carpeta_exp / "COMPLETADO.json"

    # Verificar idempotencia
    if not forzar and ruta_completado.exists() and ruta_evaluaciones_csv.exists():
        with open(ruta_completado, "r", encoding="utf-8") as f:
            resumen_prev = json.load(f)
        return resumen_prev

    # Limpiar metricas.csv previo si se reinicia para evitar acumulación de filas
    ruta_metricas_prev = carpeta_exp / "metricas.csv"
    if ruta_metricas_prev.exists():
        try:
            ruta_metricas_prev.unlink()
        except OSError:
            pass

    # Configuración de registro
    kwargs_agente = hiperparametros_extra.copy() if hiperparametros_extra else {}
    agente = instanciar_agente_por_nombre(nombre_algo, env, **kwargs_agente)
    agente.fijar_semilla(semilla)

    config_dict = {
        "hash_sha256": env.config.hash_sha256,
        "tag": tag,
        "nivel": nivel,
        "algoritmo": nombre_algo,
        "semilla": semilla,
        "num_episodios": num_episodios,
        "tamano_tablero": env.tamano,
        "num_estados": env.num_estados,
        "num_acciones": env.num_acciones,
        "tamano_tabla_bytes": int(agente.Q.nbytes if hasattr(agente, "Q") else agente.V.nbytes),
        "hiperparametros": {
            "alpha": agente.alpha,
            "gamma": agente.gamma,
            "epsilon_inicio": getattr(agente, "epsilon_inicio", 0.0),
            "epsilon_min": getattr(agente, "epsilon_min", 0.0),
            "epsilon_decay": getattr(agente, "epsilon_decay", "ninguno"),
        },
    }

    registro = RegistroMetricas(
        carpeta_destino=carpeta_exp,
        num_estados=env.num_estados,
        config_dict=config_dict,
        frecuencia_checkpoint=frecuencia_checkpoint,
    )

    # Inicializar evaluaciones.csv
    with open(ruta_evaluaciones_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episodio",
            "tasa_salida",
            "tasa_captura",
            "tasa_tiempo",
            "recompensa_media",
            "pasos_medios",
            "giros_medios",
            "diff_v_s0",
            "norm_inf_v",
            "rmse_v",
            "concordancia_greedy_pct",
            "rmse_v_pond",
            "concordancia_greedy_pond_pct",
            "norm_inf_v_v10",
            "rmse_v_v10",
            "concordancia_greedy_v10_pct",
            "subopt_v_s0",
            "v_pi_eps_s0",
            "acciones_suicidas_pct",
        ])

    # Snapshots y Replays
    snapshots = getattr(env.config.experimento, "snapshots", [1, 50, 100, 500, "final"])
    replays = [1, 100, "final"]

    # Reanudar desde checkpoint si existe (a menos que se fuerce reiniciar)
    ep_inicio = 1
    if forzar:
        for f_viejo in [carpeta_exp / "checkpoint.npz", ruta_completado, carpeta_exp / "metricas.csv"]:
            if f_viejo.exists():
                try:
                    f_viejo.unlink()
                except Exception:
                    pass
    else:
        ep_reanudado = registro.cargar_checkpoint(agente)
        if ep_reanudado > 0:
            ep_inicio = ep_reanudado + 1

    semilla_partida_base = semilla * 100_000

    # Ciclo de entrenamiento con evaluaciones intercaladas
    bloque = evaluar_cada if evaluar_cada > 0 else num_episodios
    ep_actual = ep_inicio
    res_eval = {}

    while ep_actual <= num_episodios:
        ep_objetivo = min(ep_actual + bloque - 1, num_episodios)
        
        # Entrenar bloque
        agente.entrenar(
            num_episodios=ep_objetivo,
            inicio_episodio=ep_actual,
            total_episodios_decay=num_episodios,
            registro=registro,
            snapshots=snapshots,
            replays=replays,
            semilla_partida_base=semilla_partida_base,
            es_final=(ep_objetivo >= num_episodios),
        )

        # Evaluación periódica
        res_eval = evaluar_desempeno_agente(
            env=env,
            agente=agente,
            num_partidas=partidas_evaluacion,
            semilla_base=888_000 + ep_objetivo * 7,
            V_ref=V_ref,
            pol_ref=pol_ref,
            visitas=registro.visitas,
        )

        with open(ruta_evaluaciones_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                ep_objetivo,
                f"{res_eval['tasa_salida']:.2f}" if res_eval['tasa_salida'] is not None else "",
                f"{res_eval['tasa_captura']:.2f}" if res_eval['tasa_captura'] is not None else "",
                f"{res_eval['tasa_tiempo']:.2f}" if res_eval['tasa_tiempo'] is not None else "",
                f"{res_eval['recompensa_media']:.4f}" if res_eval['recompensa_media'] is not None else "",
                f"{res_eval['pasos_medios']:.2f}" if res_eval['pasos_medios'] is not None else "",
                f"{res_eval['giros_medios']:.2f}" if res_eval['giros_medios'] is not None else "",
                f"{res_eval['diff_v_s0']:.6f}" if res_eval['diff_v_s0'] is not None else "",
                f"{res_eval['norm_inf_v']:.6f}" if res_eval['norm_inf_v'] is not None else "",
                f"{res_eval['rmse_v']:.6f}" if res_eval['rmse_v'] is not None else "",
                f"{res_eval['concordancia_greedy_pct']:.2f}" if res_eval['concordancia_greedy_pct'] is not None else "",
                f"{res_eval['rmse_v_pond']:.6f}" if res_eval['rmse_v_pond'] is not None else "",
                f"{res_eval['concordancia_greedy_pond_pct']:.2f}" if res_eval['concordancia_greedy_pond_pct'] is not None else "",
                f"{res_eval['norm_inf_v_v10']:.6f}" if res_eval['norm_inf_v_v10'] is not None else "",
                f"{res_eval['rmse_v_v10']:.6f}" if res_eval['rmse_v_v10'] is not None else "",
                f"{res_eval['concordancia_greedy_v10_pct']:.2f}" if res_eval['concordancia_greedy_v10_pct'] is not None else "",
                f"{res_eval['subopt_v_s0']:.6f}" if res_eval['subopt_v_s0'] is not None else "",
                f"{res_eval['v_pi_eps_s0']:.6f}" if res_eval['v_pi_eps_s0'] is not None else "",
                f"{res_eval['acciones_suicidas_pct']:.2f}" if res_eval['acciones_suicidas_pct'] is not None else "",
            ])

        ep_actual = ep_objetivo + 1

    if not res_eval:
        res_eval = evaluar_desempeno_agente(
            env=env,
            agente=agente,
            num_partidas=partidas_evaluacion,
            semilla_base=888_000 + num_episodios * 7,
            V_ref=V_ref,
            pol_ref=pol_ref,
            visitas=registro.visitas,
        )

    tiempo_total_seg = time.time() - t0_corrida
    resumen_final = {
        "algoritmo": nombre_algo,
        "nivel": nivel,
        "semilla": semilla,
        "num_episodios": num_episodios,
        "tiempo_computo_segundos": float(tiempo_total_seg),
        "tamano_tabla_bytes": int(agente.Q.nbytes if hasattr(agente, "Q") else agente.V.nbytes),
        "evaluacion_final": res_eval,
    }

    registro.marcar_completado(resumen_final)
    return resumen_final


def _worker_tarea_entrenamiento(args_tupla):
    """Función de envoltura para multiprocesamiento."""
    (
        perfil,
        nombre_algo,
        nivel,
        semilla,
        num_episodios,
        evaluar_cada,
        partidas_eval,
        ruta_base,
        V_ref,
        pol_ref,
        kwargs_extra,
        forzar,
    ) = args_tupla

    cfg = cargar_config("reglas.yaml", perfil=perfil)
    env = CallesAvenidasEnv(config=cfg)

    return ejecutar_entrenamiento_con_evaluaciones(
        env=env,
        nombre_algo=nombre_algo,
        nivel=nivel,
        semilla=semilla,
        num_episodios=num_episodios,
        evaluar_cada=evaluar_cada,
        partidas_evaluacion=partidas_eval,
        ruta_base=ruta_base,
        V_ref=V_ref,
        pol_ref=pol_ref,
        hiperparametros_extra=kwargs_extra,
        forzar=forzar,
    )


class OrquestadorExperimentos:
    """
    Orquestador principal para la ejecución de experimentos a gran escala.
    """

    def __init__(
        self,
        perfil: Optional[str] = "prototipo_5x5",
        ruta_base: str = "resultados",
        n_procesos: Optional[int] = None,
    ):
        self.perfil = perfil
        self.ruta_base = Path(ruta_base)
        self.ruta_base.mkdir(parents=True, exist_ok=True)
        self.cfg = cargar_config("reglas.yaml", perfil=perfil)
        self.env = CallesAvenidasEnv(config=self.cfg)
        
        # Procesadores configurables
        self.n_procesos = n_procesos if n_procesos is not None else max(1, os.cpu_count() - 1)

        # Referencias analíticas DP
        self._cargar_o_calcular_referencias_dp()

    def _cargar_o_calcular_referencias_dp(self):
        """Prepara las referencias V*, Q*, pi* y V^pi de las políticas fijas."""
        print(f"Cargando/calculando referencias de DP para perfil '{self.perfil}'...")
        ref = cargar_referencia_dp(self.env)
        if ref is not None:
            self.V_opt = ref["V"]
            self.pol_opt = ref["politica"]
        else:
            V_opt, _, pol_opt, _ = iteracion_valor(self.env)
            self.V_opt = V_opt
            self.pol_opt = pol_opt

        # V^pi para TD(0) codiciosa_simple
        ag_cod = AgenteTD0(self.env, politica_fija="codiciosa_simple")
        pol_cod = ag_cod.obtener_politica()
        self.V_pi_codiciosa = evaluacion_politica(self.env, pol_cod, gamma=self.cfg.hiperparametros.gamma)

        # V^pi para TD(0) aleatoria
        ag_aleat = AgenteTD0(self.env, politica_fija="aleatoria")
        pol_aleat = ag_aleat.obtener_politica()
        self.V_pi_aleatoria = evaluacion_politica(self.env, pol_aleat, gamma=self.cfg.hiperparametros.gamma)
        print("Referencias analíticas de DP preparadas correctamente.")

    def obtener_referencias_para_algoritmo(self, algo: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Retorna (V_ref, pol_ref) apropiados para cada algoritmo."""
        algo_l = algo.lower()
        if "codiciosa" in algo_l:
            return self.V_pi_codiciosa, None
        elif "aleatoria" in algo_l:
            return self.V_pi_aleatoria, None
        else:
            return self.V_opt, self.pol_opt

    def ejecutar_protocolo_completo(
        self,
        niveles: List[str] = ["nivel0"],
        algoritmos: Optional[List[str]] = None,
        semillas: Optional[List[int]] = None,
        num_episodios_override: Optional[int] = None,
        evaluar_cada: Optional[int] = None,
        partidas_evaluacion: Optional[int] = None,
        forzar: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Ejecuta todas las combinaciones de (nivel x algoritmo x semilla) en paralelo
        mostrando barra de progreso y tiempo estimado restante.
        """
        if algoritmos is None:
            algoritmos = ALGORITMOS_OFICIALES
        if semillas is None:
            semillas = list(self.cfg.experimento.semillas)

        ev_cada = evaluar_cada if evaluar_cada is not None else int(self.cfg.experimento.evaluar_cada)
        p_eval = partidas_evaluacion if partidas_evaluacion is not None else int(self.cfg.experimento.partidas_evaluacion)

        # Construir lista de tareas
        tareas = []
        for nivel in niveles:
            if num_episodios_override is not None:
                n_eps = num_episodios_override
            else:
                ep_cfg = self.cfg.experimento.episodios
                n_eps = int(getattr(ep_cfg, nivel, ep_cfg.get(nivel, 500)))

            for algo in algoritmos:
                V_ref, pol_ref = self.obtener_referencias_para_algoritmo(algo)
                for sem in semillas:
                    args_tarea = (
                        self.perfil,
                        algo,
                        nivel,
                        sem,
                        n_eps,
                        ev_cada,
                        p_eval,
                        str(self.ruta_base),
                        V_ref,
                        pol_ref,
                        {},  # kwargs extra
                        forzar,
                    )
                    tareas.append(args_tarea)

        total_tareas = len(tareas)
        print(f"\n" + "=" * 80)
        print(f"LANZANDO PROTOCOLO EXPERIMENTAL: {total_tareas} ejecuciones totales")
        print(f"Perfil: {self.perfil} | Procesos paralelos: {self.n_procesos}")
        print("=" * 80)

        t_inicio = time.time()
        completadas = 0
        resultados = []

        if self.n_procesos <= 1:
            # Ejecución secuencial
            for tarea in tareas:
                res = _worker_tarea_entrenamiento(tarea)
                resultados.append(res)
                completadas += 1
                self._imprimir_progreso(completadas, total_tareas, t_inicio, res)
        else:
            # Ejecución paralela
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=self.n_procesos) as pool:
                for res in pool.imap_unordered(_worker_tarea_entrenamiento, tareas):
                    resultados.append(res)
                    completadas += 1
                    self._imprimir_progreso(completadas, total_tareas, t_inicio, res)

        t_total = time.time() - t_inicio
        print(f"\n[FIN] {total_tareas} ejecuciones finalizadas en {t_total:.2f} s ({datetime.timedelta(seconds=int(t_total))}).")
        return resultados

    def _imprimir_progreso(self, completadas: int, total: int, t_inicio: float, ultimo_res: Dict[str, Any]):
        tiempo_transcurrido = time.time() - t_inicio
        t_por_tarea = tiempo_transcurrido / max(1, completadas)
        restantes = total - completadas
        eta_seg = int(restantes * t_por_tarea)
        eta_str = str(datetime.timedelta(seconds=eta_seg))

        pct = (completadas / total) * 100.0
        algo = ultimo_res.get("algoritmo", "")
        sem = ultimo_res.get("semilla", 0)
        ev = ultimo_res.get("evaluacion_final", {})
        salida_pct = ev.get("tasa_salida", 0.0)

        print(
            f"[{completadas:02d}/{total:02d} - {pct:5.1f}%] ETA: {eta_str} | "
            f"Terminó: {algo} (seed {sem}) -> Salida: {salida_pct:5.1f}% | "
            f"T_tarea: {ultimo_res.get('tiempo_computo_segundos', 0.0):.2f}s"
        )

    def ejecutar_barrido_sensibilidad(
        self,
        algoritmo: str = "qlearning",
        cuadricula: Optional[Dict[str, List[Any]]] = None,
        semillas: List[int] = [0, 1, 2],
        num_episodios: int = 500,
        evaluar_cada: int = 100,
        partidas_eval: int = 50,
    ) -> Path:
        """
        Ejecuta un barrido en cuadrícula de sensibilidad de hiperparámetros:
        alpha x epsilon_decay y gamma sobre 3 semillas.
        Guarda los resultados estructurados en 'resultados/sensibilidad/'.
        """
        if cuadricula is None:
            cuadricula = {
                "alpha": [0.05, 0.10, 0.20],
                "gamma": [0.90, 0.95, 0.99],
                "epsilon_decay": ["por_episodio_exponencial", "lineal"],
            }

        dir_sens = self.ruta_base / "sensibilidad"
        dir_sens.mkdir(parents=True, exist_ok=True)
        ruta_resumen_csv = dir_sens / "resumen_sensibilidad.csv"

        V_ref, pol_ref = self.obtener_referencias_para_algoritmo(algoritmo)

        claves = list(cuadricula.keys())
        combinaciones = list(itertools.product(*[cuadricula[k] for k in claves]))
        total_comb = len(combinaciones) * len(semillas)

        print(f"\nIniciando barrido de sensibilidad: {len(combinaciones)} combinaciones x {len(semillas)} semillas ({total_comb} corridas)...")

        with open(ruta_resumen_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(claves + [
                "semilla", "tasa_salida", "recompensa_media", "pasos_medios",
                "giros_medios", "rmse_v", "concordancia_greedy_pct", "tiempo_seg"
            ])

            for comb in combinaciones:
                params = dict(zip(claves, comb))
                for sem in semillas:
                    cfg_copia = copy.deepcopy(self.cfg)
                    for k_p, v_p in params.items():
                        if hasattr(cfg_copia.hiperparametros, k_p):
                            setattr(cfg_copia.hiperparametros, k_p, v_p)
                    env_sens = CallesAvenidasEnv(config=cfg_copia)

                    res = ejecutar_entrenamiento_con_evaluaciones(
                        env=env_sens,
                        nombre_algo=algoritmo,
                        nivel="sensibilidad",
                        semilla=sem,
                        num_episodios=num_episodios,
                        evaluar_cada=evaluar_cada,
                        partidas_evaluacion=partidas_eval,
                        ruta_base=str(dir_sens),
                        V_ref=V_ref,
                        pol_ref=pol_ref,
                        hiperparametros_extra=params,
                        forzar=True,
                    )
                    ev = res.get("evaluacion_final", {})
                    writer.writerow([params[k] for k in claves] + [
                        sem,
                        f"{ev.get('tasa_salida', 0.0):.2f}",
                        f"{ev.get('recompensa_media', 0.0):.4f}",
                        f"{ev.get('pasos_medios', 0.0):.2f}",
                        f"{ev.get('giros_medios', 0.0):.2f}",
                        f"{ev.get('rmse_v', 0.0):.6f}" if ev.get('rmse_v') is not None else "",
                        f"{ev.get('concordancia_greedy_pct', 0.0):.2f}" if ev.get('concordancia_greedy_pct') is not None else "",
                        f"{res.get('tiempo_computo_segundos', 0.0):.2f}",
                    ])

        print(f"Barrido de sensibilidad guardado en: {ruta_resumen_csv}")
        return ruta_resumen_csv

    def estimar_tiempo_7x7(self, partidas_test: int = 100) -> Dict[str, Any]:
        """
        Ejecuta un micro-benchmark sobre el entorno oficial 7x7 para proyectar
        el tiempo de cómputo total requerido para el protocolo de 7x7.
        """
        print("\n" + "=" * 80)
        print("ESTIMACIÓN EMPÍRICA DE TIEMPO PARA EL ENTORNO OFICIAL 7X7")
        print("=" * 80)
        cfg_7x7 = cargar_config("reglas.yaml", perfil=None)
        env_7x7 = CallesAvenidasEnv(config=cfg_7x7)

        # Medir tiempo por 100 episodios en 7x7
        ag = AgenteQLearning(env_7x7)
        t0 = time.time()
        ag.entrenar(num_episodios=partidas_test)
        t_trans = time.time() - t0
        t_por_ep = t_trans / partidas_test

        ep_nivel0 = int(cfg_7x7.experimento.episodios.get("nivel0", 30000))
        n_semillas = len(cfg_7x7.experimento.semillas)
        n_algos = len(ALGORITMOS_OFICIALES)

        # Proyección secuencial y paralela
        total_ep_nivel0 = ep_nivel0 * n_semillas * n_algos
        tiempo_secuencial_seg = total_ep_nivel0 * t_por_ep
        tiempo_paralelo_seg = tiempo_secuencial_seg / float(self.n_procesos)

        proyeccion = {
            "tiempo_por_episodio_7x7_seg": t_por_ep,
            "episodios_por_segundo": 1.0 / t_por_ep if t_por_ep > 0 else 0.0,
            "episodios_nivel0": ep_nivel0,
            "total_corridas": n_semillas * n_algos,
            "total_episodios_nivel0": total_ep_nivel0,
            "tiempo_proyectado_secuencial": str(datetime.timedelta(seconds=int(tiempo_secuencial_seg))),
            "tiempo_proyectado_paralelo": str(datetime.timedelta(seconds=int(tiempo_paralelo_seg))),
            "procesos_utilizados": self.n_procesos,
        }

        print(f"Velocidad medida en 7x7: {proyeccion['episodios_por_segundo']:.1f} episodios/segundo ({t_por_ep*1000:.2f} ms/ep)")
        print(f"Total episodios (nivel0 = {ep_nivel0} ep x {n_algos} algos x {n_semillas} semillas): {total_ep_nivel0:,} episodios")
        print(f"Tiempo proyectado (1 proceso secuencial): {proyeccion['tiempo_proyectado_secuencial']}")
        print(f"Tiempo proyectado ({self.n_procesos} procesos paralelos) : {proyeccion['tiempo_proyectado_paralelo']}")
        return proyeccion


def parse_args():
    parser = argparse.ArgumentParser(description="Runner de Experimentos RL (Fase 5)")
    parser.add_argument("--perfil", type=str, default="prototipo_5x5")
    parser.add_argument("--nivel", type=str, default="nivel0")
    parser.add_argument("--algoritmos", nargs="+", default=None)
    parser.add_argument("--semillas", nargs="+", type=int, default=None)
    parser.add_argument("--episodios", type=int, default=None)
    parser.add_argument("--procesos", type=int, default=None)
    parser.add_argument("--sensibilidad", action="store_true")
    parser.add_argument("--forzar", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    orquestador = OrquestadorExperimentos(
        perfil=args.perfil,
        n_procesos=args.procesos,
    )

    if args.sensibilidad:
        orquestador.ejecutar_barrido_sensibilidad()
    else:
        orquestador.ejecutar_protocolo_completo(
            niveles=[args.nivel],
            algoritmos=args.algoritmos,
            semillas=args.semillas,
            num_episodios_override=args.episodios,
            forzar=args.forzar,
        )

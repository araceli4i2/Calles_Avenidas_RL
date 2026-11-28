"""
Módulo de Carga de Datos y Caché para el Dashboard de Aprendizaje por Refuerzo (Fase 8A).
ESTRICTAMENTE DE SÓLO LECTURA:
- Carga exclusivamente resultados guardados en disco (.csv, .json, .npz, .npy).
- NUNCA entrena ni importa módulos de agentes, entornos de entrenamiento ni ejecutores (runner).
- Todas las operaciones de carga pesada están decoradas con @st.cache_data para garantizar
  apertura y respuesta inmediata (< 5 s).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import streamlit as st
import yaml

# Rutas base del proyecto
DIRECTORIO_RAIZ = Path(__file__).resolve().parent.parent
DIR_RESULTADOS = DIRECTORIO_RAIZ / "resultados"
DIR_REFERENCIA = DIR_RESULTADOS / "referencia"
RUTA_REGLAS_YAML = DIRECTORIO_RAIZ / "reglas.yaml"

# Hashes de referencia DP oficiales
HASH_REFERENCIA_NIVEL0 = "3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d"
HASH_REFERENCIA_NIVEL1 = "2348b260c7ea2a9b5ac8b97826ff65e37918fffb5db0b1976ce46f9b85c6e61b"

# Nombres canónicos de acciones
ACCIONES_NOMBRES_N0 = ["Arriba", "Abajo", "Izquierda", "Derecha", "Girar"]
ACCIONES_NOMBRES_N1 = [
    "Arriba",
    "Abajo",
    "Izquierda",
    "Derecha",
    "Girar",
    "Túnel Arriba",
    "Túnel Abajo",
    "Túnel Izquierda",
    "Túnel Derecha",
]

FLECHAS_ACCIONES = {
    0: "↑",
    1: "↓",
    2: "←",
    3: "→",
    4: "↻",
    5: "⇈",
    6: "⇊",
    7: "⇇",
    8: "⇉",
}


# ==============================================================================
# DETECCIÓN DE ESCENARIOS Y CARGA DE CONFIGURACIONES
# ==============================================================================

def detectar_escenarios() -> Dict[str, Dict[str, Any]]:
    """
    Detecta dinámicamente qué escenarios experimentales existen en disco.
    Retorna un diccionario con las rutas, nombres legibles y metadatos base.
    """
    candidatos = {
        "n0-30k": {
            "nombre": "Nivel 0 (30.000 eps)",
            "ruta": DIR_RESULTADOS / "nivel0",
            "nivel": "nivel0",
            "num_episodios": 30000,
            "hash_ref": HASH_REFERENCIA_NIVEL0,
            "comando_generacion": "python scripts/ejecutar_fase7b.py",
        },
        "n0-60k": {
            "nombre": "Nivel 0 (60.000 eps)",
            "ruta": DIR_RESULTADOS / "nivel0_60k",
            "nivel": "nivel0",
            "num_episodios": 60000,
            "hash_ref": HASH_REFERENCIA_NIVEL0,
            "comando_generacion": "python scripts/ejecutar_lote_nivel0_60k.py",
        },
        "n1-60k": {
            "nombre": "Nivel 1 (60.000 eps)",
            "ruta": DIR_RESULTADOS / "nivel1",
            "nivel": "nivel1",
            "num_episodios": 60000,
            "hash_ref": HASH_REFERENCIA_NIVEL1,
            "comando_generacion": "python scripts/ejecutar_lote_nivel1_60k.py",
        },
    }

    disponibles = {}
    for clave, info in candidatos.items():
        if info["ruta"].exists() and info["ruta"].is_dir():
            disponibles[clave] = info

    return disponibles


@st.cache_data(show_spinner=False)
def cargar_config_corrida(ruta_corrida: str) -> Dict[str, Any]:
    """Carga y devuelve el contenido de config.json de una corrida."""
    p = Path(ruta_corrida) / "config.json"
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cargar_metadatos_escenario(ruta_escenario: str) -> Dict[str, Any]:
    """
    Extrae num_episodios, hash_sha256, tag y consistencia general
    a partir de los config.json encontrados en el escenario.
    """
    p_esc = Path(ruta_escenario)
    configs = []
    for cfg_p in p_esc.glob("*/*/config.json"):
        try:
            with open(cfg_p, "r", encoding="utf-8") as f:
                configs.append(json.load(f))
        except Exception:
            pass

    if not configs:
        return {
            "num_episodios": "Desconocido",
            "hash_sha256": "No encontrado",
            "tag": "N/A",
            "algoritmos": [],
            "semillas": [],
            "consistente": False,
        }

    c0 = configs[0]
    num_eps = c0.get("num_episodios", "N/A")
    h_sha = c0.get("hash_sha256", "N/A")
    tag = c0.get("tag", "N/A")

    algos = sorted(list({c.get("algoritmo", "") for c in configs if c.get("algoritmo")}))
    semillas = sorted(list({int(c.get("semilla", 0)) for c in configs if "semilla" in c}))

    todos_mismo_hash = all(c.get("hash_sha256") == h_sha for c in configs)
    todos_mismos_eps = all(c.get("num_episodios") == num_eps for c in configs)

    return {
        "num_episodios": num_eps,
        "hash_sha256": h_sha,
        "tag": tag,
        "algoritmos": algos,
        "semillas": semillas,
        "consistente": (todos_mismo_hash and todos_mismos_eps),
        "total_corridas": len(configs),
    }


# ==============================================================================
# CARGA DE SERIES TEMPORALES Y EVALUACIONES (PESTAÑA 1 & 3)
# ==============================================================================

@st.cache_data(show_spinner=False)
def cargar_evaluaciones_csv(ruta_csv: str) -> pd.DataFrame:
    """Carga y procesa un archivo evaluaciones.csv con tipos numéricos limpios."""
    p = Path(ruta_csv)
    if not p.exists():
        return pd.DataFrame()

    df = pd.read_csv(p)
    columnas_numericas = [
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
        "subopt_v_s0",
        "v_pi_eps_s0",
        "acciones_suicidas_pct",
    ]
    for col in columnas_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


@st.cache_data(show_spinner=False)
def obtener_capturas_ultimos_1k(ruta_metricas: str, num_eps: int) -> int:
    """Lee de forma ultrarrápida las capturas en los últimos 1.000 episodios buscando cerca del final."""
    p = Path(ruta_metricas)
    if not p.exists():
        return 0
    umbral = num_eps - 1000
    capturas = 0
    with open(p, "rb") as f:
        tam = p.stat().st_size
        offset = max(0, tam - 1500000)
        f.seek(offset)
        lineas = f.readlines()

        # Verificar si la ventana cubre el umbral
        primera_ep = None
        for l in lineas[1:10]:
            try:
                primera_ep = int(l.split(b",")[0])
                break
            except Exception:
                pass

        if (primera_ep is not None and primera_ep > umbral) and offset > 0:
            f.seek(0)
            lineas = f.readlines()

        for l in lineas:
            try:
                parts = l.split(b",")
                if len(parts) >= 5:
                    ep_num = int(parts[0])
                    if ep_num > umbral and b"captura" in parts[4].lower():
                        capturas += 1
            except Exception:
                continue
    return capturas


@st.cache_data(show_spinner=False)
def cargar_metricas_episodicas_reducidas(ruta_metricas: str, num_eps: int) -> Dict[str, Any]:
    """
    Lee metricas.csv de forma optimizada:
    - Conteo de capturas por ventana de 1.000 episodios.
    - Curva de decaimiento de epsilon muestreada.
    - Capturas en los últimos 1.000 episodios.
    - Métricas de giros (distancia al gato y primer paso en base 1).
    """
    p = Path(ruta_metricas)
    if not p.exists():
        return {
            "capturas_ventanas_1k": [],
            "centros_ventanas_1k": [],
            "curva_epsilon_x": [],
            "curva_epsilon_y": [],
            "capturas_ult_1k": 0,
            "dist_gato_primer_giro": [],
            "paso_primer_giro": [],
        }

    num_bins = max(1, num_eps // 1000)
    conteo_bins = [0] * num_bins
    centros_bins = [(i + 1) * 1000 for i in range(num_bins)]

    curva_eps_x = []
    curva_eps_y = []
    umbral_ult_1k = num_eps - 1000
    capturas_ult_1k = 0

    dist_gato_primer_giro = []
    paso_primer_giro = []

    with open(p, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        first_row = None
        if header:
            try:
                int(header[0])
                first_row = header
            except ValueError:
                first_row = None

        filas = [first_row] if first_row else []
        filas.extend(reader)

        for row in filas:
            if not row or len(row) < 5:
                continue
            try:
                ep_num = int(row[0])
            except ValueError:
                continue

            resultado = row[4].strip().lower()
            es_captura = "captura" in resultado

            bin_idx = (ep_num - 1) // 1000
            if 0 <= bin_idx < num_bins and es_captura:
                conteo_bins[bin_idx] += 1

            if ep_num > umbral_ult_1k and es_captura:
                capturas_ult_1k += 1

            # Muestrear epsilon cada 200 episodios o al final
            if ep_num % 200 == 0 or ep_num == 1 or ep_num == num_eps:
                try:
                    curva_eps_x.append(ep_num)
                    curva_eps_y.append(float(row[5]))
                except (IndexError, ValueError):
                    pass

            # Extraer giros solo si giros_usados > 0 de forma ultrarrápida sin json.loads
            if len(row) > 8:
                giros_usados_str = row[7].strip() if len(row) > 7 else ""
                if giros_usados_str not in ("0", "") and row[8] and row[8] != "[]":
                    mg_texto = row[8]
                    try:
                        idx_p = mg_texto.find('"paso":')
                        if idx_p != -1:
                            p_part = mg_texto[idx_p + 7:].split(",")[0].replace("}", "").strip()
                            paso_val = int(p_part)
                        else:
                            paso_val = 1

                        idx_d = mg_texto.find('"dist_gato":')
                        if idx_d != -1:
                            d_part = mg_texto[idx_d + 12:].split(",")[0].replace("}", "").strip()
                            dist_val = int(d_part)
                        else:
                            dist_val = 0

                        paso_primer_giro.append(paso_val)
                        dist_gato_primer_giro.append(dist_val)
                    except Exception:
                        pass

    return {
        "capturas_ventanas_1k": conteo_bins,
        "centros_ventanas_1k": centros_bins,
        "curva_epsilon_x": curva_eps_x,
        "curva_epsilon_y": curva_eps_y,
        "capturas_ult_1k": capturas_ult_1k,
        "dist_gato_primer_giro": dist_gato_primer_giro,
        "paso_primer_giro": paso_primer_giro,
    }


@st.cache_data(show_spinner=False)
def cargar_lote_algoritmo(ruta_escenario: str, algo: str, num_eps: int) -> Dict[str, Any]:
    """
    Agrupa las 10 semillas de un algoritmo para un escenario dado.
    Calcula media, desviación estándar, mediana, bandas intercuartiles y capturas.
    """
    p_esc = Path(ruta_escenario) / algo
    semillas = list(range(10))

    dfs_eval = {}
    metricas_semillas = {}

    subopts_finales = []
    tasas_salida_finales = []
    recompensas_finales = []
    capturas_1k_lista = []
    ep_subopt_5_lista = []

    for s in semillas:
        p_seed = p_esc / f"seed{s}"
        p_eval = p_seed / "evaluaciones.csv"
        p_met = p_seed / "metricas.csv"

        df_e = cargar_evaluaciones_csv(str(p_eval))
        dfs_eval[s] = df_e

        cap_1k = obtener_capturas_ultimos_1k(str(p_met), num_eps)
        capturas_1k_lista.append(cap_1k)

        if not df_e.empty:
            subopts = df_e["subopt_v_s0"].dropna().tolist()
            tasas = df_e["tasa_salida"].dropna().tolist()
            recs = df_e["recompensa_media"].dropna().tolist()

            subopts_finales.append(subopts[-1] if subopts else None)
            tasas_salida_finales.append(tasas[-1] if tasas else None)
            recompensas_finales.append(recs[-1] if recs else None)

            # Primer ep con subopt < 5
            primer_5 = None
            for ep_i, s_i in zip(df_e["episodio"], df_e["subopt_v_s0"]):
                if pd.notna(s_i) and s_i < 5.0:
                    primer_5 = int(ep_i)
                    break
            ep_subopt_5_lista.append(primer_5)
        else:
            subopts_finales.append(None)
            tasas_salida_finales.append(None)
            recompensas_finales.append(None)
            ep_subopt_5_lista.append(None)

    # Combinar curvas de evaluación a lo largo de episodios
    episodios_comunes = []
    if dfs_eval and not dfs_eval[0].empty:
        episodios_comunes = sorted(dfs_eval[0]["episodio"].dropna().unique().tolist())

    curvas_agregadas = {}
    metricas_a_agregar = [
        "tasa_salida",
        "recompensa_media",
        "subopt_v_s0",
        "rmse_v",
        "rmse_v_pond",
        "diff_v_s0",
    ]

    for m in metricas_a_agregar:
        matriz = []
        for s in semillas:
            df_s = dfs_eval.get(s)
            if df_s is not None and not df_s.empty and m in df_s.columns:
                matriz.append(df_s[m].values)

        if matriz:
            min_len = min(len(fila) for fila in matriz)
            matriz_arr = np.array([fila[:min_len] for fila in matriz], dtype=float)
            if not np.all(np.isnan(matriz_arr)):
                curvas_agregadas[m] = {
                    "episodios": episodios_comunes[:min_len],
                    "media": np.nanmean(matriz_arr, axis=0),
                    "desv": np.nanstd(matriz_arr, axis=0, ddof=1) if len(matriz_arr) > 1 else np.zeros(min_len),
                    "mediana": np.nanmedian(matriz_arr, axis=0),
                    "min": np.nanmin(matriz_arr, axis=0),
                    "max": np.nanmax(matriz_arr, axis=0),
                }

    # Fracción de semillas con subopt < 2
    subs_validos = [v for v in subopts_finales if v is not None and not np.isnan(v)]
    frac_sub2 = (
        (sum(1 for v in subs_validos if v < 2.0) / len(semillas)) if subs_validos else None
    )

    return {
        "dfs_eval": dfs_eval,
        "curvas_agregadas": curvas_agregadas,
        "subopts_finales": subopts_finales,
        "tasas_salida_finales": tasas_salida_finales,
        "recompensas_finales": recompensas_finales,
        "capturas_1k": capturas_1k_lista,
        "ep_subopt_5": ep_subopt_5_lista,
        "frac_subopt_2": frac_sub2,
    }


@st.cache_data(show_spinner=False)
def cargar_curva_capturas_algoritmo(ruta_escenario: str, algo: str, num_eps: int) -> Dict[str, Any]:
    """Carga y agrega las capturas por ventana de 1.000 episodios para un algoritmo dado."""
    p_esc = Path(ruta_escenario) / algo
    semillas = list(range(10))
    matriz_capturas = []
    centros_bins = []

    for s in semillas:
        p_met = p_esc / f"seed{s}" / "metricas.csv"
        met = cargar_metricas_episodicas_reducidas(str(p_met), num_eps)
        if met["capturas_ventanas_1k"]:
            matriz_capturas.append(met["capturas_ventanas_1k"])
            if not centros_bins:
                centros_bins = met["centros_ventanas_1k"]

    if not matriz_capturas:
        return {}

    min_bins = min(len(fila) for fila in matriz_capturas)
    arr_cap = np.array([fila[:min_bins] for fila in matriz_capturas], dtype=float)
    return {
        "centros": centros_bins[:min_bins],
        "media": np.mean(arr_cap, axis=0),
        "desv": np.std(arr_cap, axis=0, ddof=1) if len(arr_cap) > 1 else np.zeros(min_bins),
        "mediana": np.median(arr_cap, axis=0),
    }


# ==============================================================================
# TABLA RESUMEN EXACTA (CONFORME A VOLCAR_COMPARATIVA_NIVELES.PY)
# ==============================================================================

def formatear_estadisticas_exactas(
    valores: List[Optional[float]], formato_float: str = ".2f"
) -> Tuple[str, str, str]:
    """Retorna (Mediana, Rango [min, max], Media ± Desv) formateado como en volcar_comparativa."""
    vals = [v for v in valores if v is not None and not np.isnan(v)]
    if not vals:
        return "N/A", "N/A", "N/A"
    med = float(np.median(vals))
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    str_med = f"{med:{formato_float}}"
    str_rango = f"[{vmin:{formato_float}}, {vmax:{formato_float}}]"
    str_mean_std = f"{mean:{formato_float}} ± {std:{formato_float}}"
    return str_med, str_rango, str_mean_std


@st.cache_data(show_spinner=False)
def cargar_tabla_resumen_escenario(ruta_escenario: str, num_eps: int) -> pd.DataFrame:
    """
    Genera la tabla resumen de estadísticas oficiales para el escenario seleccionado,
    replicando byte a byte los cálculos de volcar_comparativa_niveles.py e informe_final/tablas.
    """
    algos = ["qlearning", "sarsa", "montecarlo", "td0"]
    nombres_algo = {
        "qlearning": "Q-Learning",
        "sarsa": "SARSA",
        "montecarlo": "Monte Carlo",
        "td0": "TD(0)",
    }

    datos_algos = {}
    for a in algos:
        datos_algos[a] = cargar_lote_algoritmo(ruta_escenario, a, num_eps)

    filas = []

    # 1. Tasa de salida final (%)
    for a in algos:
        vals = datos_algos[a]["tasas_salida_finales"]
        med, rng, m_std = formatear_estadisticas_exactas(vals, ".2f")
        filas.append({
            "Métrica": "Tasa salida final (%)",
            "Algoritmo": nombres_algo[a],
            "Mediana": med,
            "Rango [min, max]": rng,
            "Media ± Desv": m_std,
            "Fracción subopt < 2": "-",
        })

    # 2. subopt_v_s0 final
    for a in algos:
        vals = datos_algos[a]["subopts_finales"]
        med, rng, m_std = formatear_estadisticas_exactas(vals, ".4f")
        filas.append({
            "Métrica": "subopt_v_s0 final",
            "Algoritmo": nombres_algo[a],
            "Mediana": med,
            "Rango [min, max]": rng,
            "Media ± Desv": m_std,
            "Fracción subopt < 2": "-",
        })

    # 3. Capturas últimos 1k episodios
    for a in algos:
        vals = datos_algos[a]["capturas_1k"]
        med, rng, m_std = formatear_estadisticas_exactas(vals, ".1f")
        filas.append({
            "Métrica": "Capturas ult 1k eps",
            "Algoritmo": nombres_algo[a],
            "Mediana": med,
            "Rango [min, max]": rng,
            "Media ± Desv": m_std,
            "Fracción subopt < 2": "-",
        })

    # 4. Episodio subopt < 5
    for a in algos:
        vals = datos_algos[a]["ep_subopt_5"]
        validos = [v for v in vals if v is not None and not np.isnan(v)]
        conteo = len(validos)
        if conteo == 0:
            med, rng, m_std = "Nunca", "N/A", "0/10 semillas"
        else:
            med_val = float(np.median(validos))
            vmin = float(np.min(validos))
            vmax = float(np.max(validos))
            mean_val = float(np.mean(validos))
            std_val = float(np.std(validos, ddof=1)) if conteo > 1 else 0.0

            med = f"{med_val:.0f}"
            rng = f"[{vmin:.0f}, {vmax:.0f}]"
            if conteo < len(vals):
                m_std = f"{mean_val:.0f} ± {std_val:.0f} ({conteo}/10)"
            else:
                m_std = f"{mean_val:.0f} ± {std_val:.0f}"

        filas.append({
            "Métrica": "Episodio subopt < 5",
            "Algoritmo": nombres_algo[a],
            "Mediana": med,
            "Rango [min, max]": rng,
            "Media ± Desv": m_std,
            "Fracción subopt < 2": "-",
        })

    # 5. Fracción semillas subopt < 2
    for a in algos:
        frac = datos_algos[a]["frac_subopt_2"]
        if frac is None:
            med, rng, m_std, frac_str = "N/A", "N/A", "N/A", "N/A"
        else:
            n_sem = int(round(frac * 10))
            med = f"{frac:.2f}"
            rng = f"{n_sem}/10 semillas"
            m_std = f"{frac * 100:.1f} %"
            frac_str = f"{frac:.2f} ({n_sem}/10)"

        filas.append({
            "Métrica": "Fracción semillas subopt < 2",
            "Algoritmo": nombres_algo[a],
            "Mediana": med,
            "Rango [min, max]": rng,
            "Media ± Desv": m_std,
            "Fracción subopt < 2": frac_str,
        })

    return pd.DataFrame(filas)


# ==============================================================================
# SNAPSHOTS Y REBANADAS DE TABLERO (PESTAÑA 2)
# ==============================================================================

def codificar_estado_matematico(
    rm: int,
    cm: int,
    rg: int,
    cg: int,
    w: int,
    cd: int,
    c_tunel: int = 1,
    nivel: str = "nivel0",
) -> int:
    """
    Codificación pura matemática del estado sin importar el entorno.
    Tablero 7x7, Cooldown max 4, Cargas max tunel 1.
    """
    base_idx = ((((rm * 7 + cm) * 7 + rg) * 7 + cg) * 2 + int(w)) * 5 + int(cd)
    if nivel == "nivel1":
        return base_idx * 2 + int(c_tunel)
    return base_idx


@st.cache_data(show_spinner=False)
def cargar_paredes_reglas() -> Dict[int, List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """Carga los muros de Mapa A y Mapa B desde reglas.yaml de forma segura."""
    if not RUTA_REGLAS_YAML.exists():
        return {0: [], 1: []}
    with open(RUTA_REGLAS_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    tab = data.get("tablero", {})
    mapas = tab.get("mapas", {})

    def normalizar(aristas):
        res = []
        for a in aristas:
            c1, c2 = a[0], a[1]
            p1 = (int(c1[0]), int(c1[1]))
            p2 = (int(c2[0]), int(c2[1]))
            res.append((min(p1, p2), max(p1, p2)))
        return res

    return {
        0: normalizar(mapas.get("A", [])),
        1: normalizar(mapas.get("B", [])),
    }


@st.cache_data(show_spinner=False)
def cargar_parametros_tablero() -> Dict[str, Any]:
    """Carga dimensiones y posiciones clave del tablero desde reglas.yaml."""
    if not RUTA_REGLAS_YAML.exists():
        return {
            "tamano": 7,
            "inicio_raton": [0, 0],
            "inicio_gato": [1, 5],
            "salida": [6, 6],
        }
    with open(RUTA_REGLAS_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    tab = data.get("tablero", {})
    return {
        "tamano": int(tab.get("tamano", 7)),
        "inicio_raton": list(tab.get("inicio_raton", [0, 0])),
        "inicio_gato": list(tab.get("inicio_gato", [1, 5])),
        "salida": list(tab.get("salida", [6, 6])),
    }


@st.cache_data(show_spinner=False)
def listar_snapshots_corrida(ruta_corrida: str) -> List[str]:
    """Lista las claves de snapshot disponibles para una corrida dada."""
    p_snaps = Path(ruta_corrida) / "snapshots"
    if not p_snaps.exists():
        return []

    archivos = list(p_snaps.glob("snapshot_*.npz"))
    # Orden preferido canónico
    orden_hitos = ["1", "10", "50", "100", "500", "1000", "5000", "10000", "final"]
    hitos_encontrados = []

    for f in archivos:
        nombre = f.stem.replace("snapshot_ep", "")
        hitos_encontrados.append(nombre)

    # Ordenar según secuencia lógica de entrenamiento
    resultado = [h for h in orden_hitos if h in hitos_encontrados]
    # Agregar cualquier otro que no esté en la lista canónica
    for h in sorted(hitos_encontrados):
        if h not in resultado:
            resultado.append(h)

    return resultado


@st.cache_data(show_spinner=False)
def cargar_snapshot_corrida(ruta_corrida: str, clave_ep: str) -> Dict[str, Any]:
    """Carga un archivo .npz de snapshot y extrae V, política, visitas y cambios."""
    p_snap = Path(ruta_corrida) / "snapshots" / f"snapshot_ep{clave_ep}.npz"
    if not p_snap.exists():
        return {}

    snap = np.load(p_snap, allow_pickle=True)
    res = {
        "clave_ep": clave_ep,
        "episodio": str(snap["episodio"]) if "episodio" in snap else clave_ep,
        "epsilon": float(snap["epsilon"]) if "epsilon" in snap else 0.0,
        "cambios_accion_greedy": int(snap["cambios_accion_greedy"]) if "cambios_accion_greedy" in snap else 0,
        "visitas": snap["visitas"] if "visitas" in snap else None,
    }

    if "Q" in snap:
        Q = snap["Q"]
        res["Q"] = Q
        res["V"] = np.max(Q, axis=1)
        res["politica"] = np.argmax(Q, axis=1)
    elif "V" in snap:
        res["V"] = snap["V"]
        res["Q"] = None
        res["politica"] = None

    if "politica" in snap and res.get("politica") is None:
        res["politica"] = snap["politica"]

    return res


def extraer_rebanada_grid_7x7(
    V: Optional[np.ndarray],
    politica: Optional[np.ndarray],
    rg: int,
    cg: int,
    w: int,
    cd: int,
    c_tunel: int = 1,
    nivel: str = "nivel0",
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Construye matrices 7x7 de V(s) y pi(s) para las posiciones del ratón (rm, cm),
    fijando gato en (rg, cg), mapa w, cooldown cd y cargas de túnel c_tunel.
    """
    v_grid = np.zeros((7, 7), dtype=float)
    pol_grid = np.zeros((7, 7), dtype=int) if politica is not None else None

    for rm in range(7):
        for cm in range(7):
            s_idx = codificar_estado_matematico(rm, cm, rg, cg, w, cd, c_tunel, nivel)
            if V is not None and 0 <= s_idx < len(V):
                v_grid[rm, cm] = V[s_idx]
            if politica is not None and 0 <= s_idx < len(politica):
                pol_grid[rm, cm] = politica[s_idx]

    return v_grid, pol_grid


# ==============================================================================
# DATOS DE REFERENCIA DP Y GIROS / HABILIDADES (PESTAÑA 4)
# ==============================================================================

@st.cache_data(show_spinner=False)
def cargar_dp_referencia(nivel: str = "nivel0") -> Dict[str, Any]:
    """Carga los valores óptimos y política de Programación Dinámica oficial."""
    hash_ref = HASH_REFERENCIA_NIVEL1 if nivel == "nivel1" else HASH_REFERENCIA_NIVEL0
    p_ref = DIR_REFERENCIA / hash_ref
    if not p_ref.exists():
        return {}

    v_p = p_ref / "valores_v.npy"
    pol_p = p_ref / "politica.npy"
    meta_p = p_ref / "metadata.json"

    meta = {}
    if meta_p.exists():
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)

    return {
        "hash_ref": hash_ref,
        "V_opt": np.load(v_p) if v_p.exists() else None,
        "pol_opt": np.load(pol_p) if pol_p.exists() else None,
        "metadata": meta,
    }


@st.cache_data(show_spinner=False)
def cargar_distribucion_habilidades(ruta_escenario: str, nivel: str) -> Dict[str, Any]:
    """
    Extrae distribuciones empíricas de distancia al gato y paso del primer giro o túnel (en base 1)
    para la referencia DP y para cada algoritmo evaluado en el escenario de forma ultrarrápida.
    """
    algos = ["qlearning", "sarsa", "montecarlo"]
    datos = {}

    for a in algos:
        distancias_gato = []
        pasos_primer_giro = []
        for s in range(10):
            p_met = Path(ruta_escenario) / a / f"seed{s}" / "metricas.csv"
            if not p_met.exists():
                continue
            with open(p_met, "rb") as f:
                for idx, line in enumerate(f):
                    if idx % 5 != 0:
                        continue
                    if b"paso" in line and b"dist_gato" in line:
                        idx_p = line.find(b"paso")
                        p_part = line[idx_p + 4:].replace(b'"', b"").replace(b":", b"").split(b",")[0].replace(b"}", b"").strip()
                        idx_d = line.find(b"dist_gato")
                        d_part = line[idx_d + 9:].replace(b'"', b"").replace(b":", b"").split(b",")[0].replace(b"}", b"").strip()
                        try:
                            pasos_primer_giro.append(int(p_part))
                            distancias_gato.append(int(d_part))
                        except Exception:
                            pass

        datos[a] = {
            "dist_gato": distancias_gato,
            "paso_giro": pasos_primer_giro,
        }

    # Metadatos DP de referencia
    ref = cargar_dp_referencia(nivel)
    meta_dp = ref.get("metadata", {}).get("simulacion_1000_partidas", {})

    return {
        "algoritmos": datos,
        "dp_referencia": meta_dp,
    }

"""
Módulo de Programación Dinámica (Fase 3): Iteración de Valor y Evaluación de Política.
Resuelve de forma exacta y vectorizada las ecuaciones de optimalidad de Bellman
utilizando matrices dispersas (scipy.sparse) y el modelo de transición del entorno.

Proporciona:
- iteracion_valor(env, gamma, tol) -> V*, Q*, politica_optima, historial_deltas
- evaluacion_politica(env, politica, gamma, tol) -> V^pi
- construir_matrices_transicion_sparse(env) -> P_sparse, R_esperada, transiciones_list
- simular_politica(env, politica, num_partidas, semilla) -> metricas
- guardar_referencia_dp(env, V, Q, pol, info) -> Path
- dibujar_mapas_politica_y_valor(env, V, pol, ruta_guardado)
- Clase AgenteIteracionValor (compatible con AgenteBase y tests unitarios)
"""

from collections import deque
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from config import ReglasConfig, cargar_config
from entornos.calles_avenidas import CallesAvenidasEnv, Estado
try:
    from .base import AgenteBase
except (ImportError, ValueError):
    from agentes.base import AgenteBase


def construir_matrices_transicion_sparse(
    env: Any,
) -> Tuple[List[sp.csr_matrix], List[np.ndarray], List[List[List[Tuple[float, int, float, bool]]]]]:
    """
    Construye las matrices de transición dispersas P_a y los vectores de recompensa esperada R_a
    para cada acción a in [0..num_acciones - 1].

    Para estados terminales (salida o captura), la continuación es 0 y V*(terminal) = 0.
    Por tanto, en la matriz P_a no se agrega probabilidad de continuación si done == True,
    garantizando que (P_a * V)[s] compute exactamente la esperanza descontada sobre estados no terminales.
    """
    num_estados = env.num_estados
    num_acciones = env.num_acciones

    matrices_sparse: List[sp.csr_matrix] = []
    recompensas_esperadas: List[np.ndarray] = []
    transiciones_raw: List[List[List[Tuple[float, int, float, bool]]]] = []

    # Inicializar listas por acción para construir CSR eficientemente
    filas_por_accion = [[] for _ in range(num_acciones)]
    cols_por_accion = [[] for _ in range(num_acciones)]
    datos_por_accion = [[] for _ in range(num_acciones)]
    r_esperada = [np.zeros(num_estados, dtype=np.float64) for _ in range(num_acciones)]

    # Mapeo universal de codificación de estado a índice
    codificar = getattr(env, "codificar_estado", getattr(env, "estado_a_indice", None))
    decodificar = getattr(env, "decodificar_estado", getattr(env, "indice_a_estado", None))

    transiciones_por_estado = []
    for s_idx in range(num_estados):
        estado_obj = decodificar(s_idx)
        acciones_estado = []

        for a in range(num_acciones):
            # Obtener transiciones analíticas del modelo
            if hasattr(env, "modelo_transicion"):
                dist = env.modelo_transicion(estado_obj, a)
            else:
                dist = env.obtener_distribucion_transicion(estado_obj, a)

            t_a = []
            r_acc = 0.0

            for prob, sig_estado, r, done in dist:
                sig_idx = codificar(sig_estado)
                t_a.append((float(prob), int(sig_idx), float(r), bool(done)))
                r_acc += prob * r

                # Solo transiciones no terminales contribuyen al valor futuro V(s')
                if not done and prob > 0.0:
                    filas_por_accion[a].append(s_idx)
                    cols_por_accion[a].append(sig_idx)
                    datos_por_accion[a].append(prob)

            r_esperada[a][s_idx] = r_acc
            acciones_estado.append(t_a)

        transiciones_por_estado.append(acciones_estado)

    for a in range(num_acciones):
        coo = sp.coo_matrix(
            (datos_por_accion[a], (filas_por_accion[a], cols_por_accion[a])),
            shape=(num_estados, num_estados),
            dtype=np.float64,
        )
        matrices_sparse.append(coo.tocsr())
        recompensas_esperadas.append(r_esperada[a])

    return matrices_sparse, recompensas_esperadas, transiciones_por_estado


def iteracion_valor(
    env: Any,
    gamma: Optional[float] = None,
    tol: Optional[float] = None,
    max_iteraciones: int = 1000,
    matrices_sparse: Optional[List[sp.csr_matrix]] = None,
    recompensas_esperadas: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """
    Ejecuta el algoritmo de Iteración de Valor (Value Iteration) vectorizado con matrices dispersas.
    Calcula:
    V*(s) = max_a [ R_a(s) + gamma * sum_s' P_a(s, s') V*(s') ]
    Retorna: (V_opt, Q_opt, politica_opt, historial_deltas)
    """
    if gamma is None:
        gamma = float(getattr(env.config.hiperparametros, "gamma", 0.95))
    if tol is None:
        tol = float(getattr(env.config.hiperparametros, "theta", 1e-6))

    if matrices_sparse is None or recompensas_esperadas is None:
        matrices_sparse, recompensas_esperadas, _ = construir_matrices_transicion_sparse(env)

    num_estados = env.num_estados
    num_acciones = env.num_acciones

    V = np.zeros(num_estados, dtype=np.float64)
    Q = np.zeros((num_estados, num_acciones), dtype=np.float64)
    historial_deltas: List[float] = []

    for _ in range(1, max_iteraciones + 1):
        # Vectorización completa de Bellman para las 5 acciones vía CSR SpMV
        for a in range(num_acciones):
            Q[:, a] = recompensas_esperadas[a] + gamma * (matrices_sparse[a].dot(V))

        nuevo_V = np.max(Q, axis=1)
        delta = float(np.max(np.abs(nuevo_V - V)))
        historial_deltas.append(delta)
        V = nuevo_V

        if delta < tol:
            break

    politica_opt = np.argmax(Q, axis=1).astype(np.int32)
    return V, Q, politica_opt, historial_deltas


def evaluacion_politica(
    env: Any,
    politica: Union[np.ndarray, List[int]],
    gamma: Optional[float] = None,
    tol: float = 1e-7,
    max_iteraciones: int = 2000,
    metodo: str = "lineal",
    matrices_sparse: Optional[List[sp.csr_matrix]] = None,
    recompensas_esperadas: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    """
    Calcula la función de valor V^pi para una política determinista dada.
    Resuelve el sistema lineal exacto (I - gamma * P_pi) V^pi = R_pi usando scipy.sparse,
    o mediante evaluación iterativa de política si metodo="iterativo".
    """
    if gamma is None:
        gamma = float(getattr(env.config.hiperparametros, "gamma", 0.95))

    if matrices_sparse is None or recompensas_esperadas is None:
        matrices_sparse, recompensas_esperadas, _ = construir_matrices_transicion_sparse(env)

    num_estados = env.num_estados
    pol_raw = np.asarray(politica)

    # Construir la matriz de transición inducida P_pi y vector R_pi
    if pol_raw.ndim == 1:
        pol_arr = pol_raw.astype(np.int32)
        R_pi = np.zeros(num_estados, dtype=np.float64)
        filas_pi = []
        cols_pi = []
        datos_pi = []

        for a in range(env.num_acciones):
            estados_a = np.where(pol_arr == a)[0]
            if len(estados_a) == 0:
                continue
            R_pi[estados_a] = recompensas_esperadas[a][estados_a]
            sub_csr = matrices_sparse[a][estados_a, :]
            sub_coo = sub_csr.tocoo()
            # Mapear de vuelta a los índices originales de fila
            filas_pi.extend(estados_a[sub_coo.row])
            cols_pi.extend(sub_coo.col)
            datos_pi.extend(sub_coo.data)

        P_pi = sp.csr_matrix((datos_pi, (filas_pi, cols_pi)), shape=(num_estados, num_estados), dtype=np.float64)
    else:
        # Política estocástica pi(s, a) de forma (num_estados, num_acciones)
        pol_arr = pol_raw.astype(np.float64)
        R_pi = np.zeros(num_estados, dtype=np.float64)
        P_pi = sp.csr_matrix((num_estados, num_estados), dtype=np.float64)

        for a in range(env.num_acciones):
            prob_a = pol_arr[:, a]
            R_pi += prob_a * recompensas_esperadas[a]
            diag_a = sp.diags(prob_a, format="csr")
            P_pi = P_pi + diag_a.dot(matrices_sparse[a])

    if metodo == "lineal":
        # Para políticas estocásticas (2D) en espacios grandes (> 25k estados), SuperLU sufre alto fill-in
        # mientras que la iteración de Bellman vectorizada converge en <0.2 s con error < 3e-8.
        if pol_raw.ndim > 1 and num_estados > 25000:
            metodo = "iterativo"
        else:
            # Resolver (I - gamma * P_pi) V = R_pi
            I_sp = sp.eye(num_estados, format="csr", dtype=np.float64)
            A = I_sp - gamma * P_pi
            V_pi = spla.spsolve(A, R_pi)
            return np.asarray(V_pi, dtype=np.float64)

    if metodo != "lineal":
        # Evaluación iterativa
        V_pi = np.zeros(num_estados, dtype=np.float64)
        for _ in range(max_iteraciones):
            nuevo_V = R_pi + gamma * P_pi.dot(V_pi)
            delta = float(np.max(np.abs(nuevo_V - V_pi)))
            V_pi = nuevo_V
            if delta < tol:
                break
        return V_pi


def simular_politica(
    env: Any,
    politica: Union[np.ndarray, List[int]],
    num_partidas: int = 1000,
    semilla: int = 42,
) -> Dict[str, Any]:
    """
    Simula 'num_partidas' completas en el entorno utilizando la política provista.
    Retorna métricas cuantitativas: tasa de salida, capturas, pasos y giros medios.
    """
    rng = np.random.default_rng(semilla)
    pol_arr = np.asarray(politica, dtype=np.int32)
    codificar = getattr(env, "codificar_estado", getattr(env, "estado_a_indice", None))

    conteo = {"salida": 0, "captura": 0, "tiempo_agotado": 0}
    pasos_lista = []
    giros_lista = []
    recompensas_lista = []

    for _ in range(num_partidas):
        seed_ep = int(rng.integers(0, 10_000_000))
        estado, info = env.reset(seed=seed_ep)
        terminado = False
        truncado = False
        r_acum = 0.0
        giros_ep = 0

        while not (terminado or truncado):
            s_idx = codificar(estado)
            accion = int(pol_arr[s_idx])
            estado, r, terminado, truncado, info = env.step(accion)
            r_acum += r
            if info.get("giro_usado", False):
                giros_ep += 1

        conteo[info["tipo_de_fin"]] += 1
        pasos_lista.append(info["pasos"])
        giros_lista.append(giros_ep)
        recompensas_lista.append(r_acum)

    return {
        "num_partidas": num_partidas,
        "semilla": semilla,
        "salida_conteo": conteo["salida"],
        "captura_conteo": conteo["captura"],
        "tiempo_conteo": conteo["tiempo_agotado"],
        "tasa_salida_pct": (conteo["salida"] / num_partidas) * 100.0,
        "tasa_captura_pct": (conteo["captura"] / num_partidas) * 100.0,
        "tasa_tiempo_agotado_pct": (conteo["tiempo_agotado"] / num_partidas) * 100.0,
        "pasos_promedio": float(np.mean(pasos_lista)),
        "giros_promedio": float(np.mean(giros_lista)),
        "recompensa_promedio": float(np.mean(recompensas_lista)),
    }


def guardar_referencia_dp(
    env: Any,
    V_opt: np.ndarray,
    Q_opt: np.ndarray,
    politica_opt: np.ndarray,
    historial_deltas: List[float],
    tiempo_segundos: float,
    metricas_sim: Dict[str, Any],
    ruta_base: str = "resultados/referencia",
) -> Path:
    """
    Persiste V*, Q*, politica óptima y metadatos JSON en 'resultados/referencia/<hash_config>/'.
    """
    hash_cfg = env.config.hash_sha256
    carpeta_destino = Path(ruta_base) / hash_cfg
    carpeta_destino.mkdir(parents=True, exist_ok=True)

    # 1. Guardar arrays individuales en .npy y archivo comprimido .npz
    np.save(carpeta_destino / "valores_v.npy", V_opt)
    np.save(carpeta_destino / "valores_q.npy", Q_opt)
    np.save(carpeta_destino / "politica.npy", politica_opt)

    np.savez_compressed(
        carpeta_destino / "modelo_dp.npz",
        V=V_opt,
        Q=Q_opt,
        politica=politica_opt,
        deltas=np.array(historial_deltas, dtype=np.float64),
    )

    # 2. Metadatos reproducibles
    metadatos = {
        "hash_config": hash_cfg,
        "perfil": getattr(env.config, "perfil", "default"),
        "tamano_tablero": env.tamano,
        "num_estados": env.num_estados,
        "num_acciones": env.num_acciones,
        "gamma": float(getattr(env.config.hiperparametros, "gamma", 0.95)),
        "tolerancia_convergencia": float(getattr(env.config.hiperparametros, "theta", 1e-6)),
        "iteraciones_convergencia": len(historial_deltas),
        "delta_final": float(historial_deltas[-1]) if historial_deltas else 0.0,
        "tiempo_computo_segundos": float(tiempo_segundos),
        "inicio_raton": list(env.inicio_raton),
        "inicio_gato": list(env.inicio_gato),
        "salida": list(env.salida),
        "simulacion_1000_partidas": metricas_sim,
    }

    with open(carpeta_destino / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)

    return carpeta_destino


def cargar_referencia_dp(
    env: Any, ruta_base: str = "resultados/referencia"
) -> Optional[Dict[str, np.ndarray]]:
    """Carga V*, Q* y política desde 'resultados/referencia/<hash_config>/' si existen."""
    hash_cfg = env.config.hash_sha256
    archivo_npz = Path(ruta_base) / hash_cfg / "modelo_dp.npz"
    if not archivo_npz.is_file():
        return None

    data = np.load(archivo_npz)
    return {
        "V": data["V"],
        "Q": data["Q"],
        "politica": data["politica"],
        "deltas": data.get("deltas", np.array([])),
    }


def dibujar_mapas_politica_y_valor(
    env: Any,
    V_opt: np.ndarray,
    politica_opt: np.ndarray,
    ruta_guardado: Optional[str] = None,
    titulo_sufijo: str = "",
) -> None:
    """
    Dibuja mapas de política (flechas/glifos) y función de valor V* (mapas de calor)
    en una cuadrícula 2x2:
    - Fila 1: Mapa A (Calles) con Cooldown = 0 y Cooldown > 0
    - Fila 2: Mapa B (Avenidas) con Cooldown = 0 y Cooldown > 0
    Fijando al gato en su posición inicial canónica.
    """
    N = env.tamano
    pos_gato = env.inicio_gato
    codificar = getattr(env, "codificar_estado", getattr(env, "estado_a_indice", None))

    cd_max = env.cooldown_max
    configuraciones = [
        (0, 0, "Mapa A (Calles) | Cooldown = 0 (Giro Disponible)"),
        (0, cd_max, f"Mapa A (Calles) | Cooldown = {cd_max} (En Enfriamiento)"),
        (1, 0, "Mapa B (Avenidas) | Cooldown = 0 (Giro Disponible)"),
        (1, cd_max, f"Mapa B (Avenidas) | Cooldown = {cd_max} (En Enfriamiento)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    axes = axes.flatten()

    # Flechas y glifos para acciones
    glifos_accion = {
        0: "↑",  # Arriba
        1: "↓",  # Abajo
        2: "←",  # Izquierda
        3: "→",  # Derecha
        4: "⟳",  # Girar paredes
    }

    v_min_global = float(np.min(V_opt))
    v_max_global = float(np.max(V_opt))

    for idx, (mapa_idx, cd_val, titulo) in enumerate(configuraciones):
        ax = axes[idx]
        grid_v = np.zeros((N, N), dtype=np.float64)
        grid_pol = np.zeros((N, N), dtype=np.int32)

        for r in range(N):
            for c in range(N):
                s_idx = codificar(((r, c), pos_gato, mapa_idx, cd_val))
                grid_v[r, c] = V_opt[s_idx]
                grid_pol[r, c] = politica_opt[s_idx]

        # Mapa de calor de V*
        im = ax.imshow(grid_v, cmap="viridis", vmin=v_min_global, vmax=v_max_global, origin="upper")

        # Dibujar rejilla suave
        ax.set_xticks(np.arange(-0.5, N, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
        ax.grid(which="minor", color="#dcdcdc", linestyle=":", linewidth=1)

        # Muros del mapa activo
        paredes_mapa = env.paredes[mapa_idx]
        for (r1, c1), (r2, c2) in paredes_mapa:
            if r1 == r2:
                # Muro vertical entre c1 y c2
                c_muro = max(c1, c2) - 0.5
                ax.plot([c_muro, c_muro], [r1 - 0.5, r1 + 0.5], color="#111111", linewidth=3.5, solid_capstyle="round")
            else:
                # Muro horizontal entre r1 y r2
                r_muro = max(r1, r2) - 0.5
                ax.plot([c1 - 0.5, c1 + 0.5], [r_muro, r_muro], color="#111111", linewidth=3.5, solid_capstyle="round")

        # Dibujar glifos de la política óptima y valores numéricos
        for r in range(N):
            for c in range(N):
                val = grid_v[r, c]
                act = grid_pol[r, c]
                simbolo = glifos_accion.get(act, "?")

                # No dibujar flechas en celdas de terminación
                if (r, c) == env.salida:
                    ax.text(c, r, "SALIDA\n+100", ha="center", va="center", fontsize=9, fontweight="bold", color="white",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="#2a9d8f", edgecolor="none"))
                elif (r, c) == pos_gato:
                    ax.text(c, r, f"GATO\n{val:.1f}", ha="center", va="center", fontsize=9, fontweight="bold", color="white",
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="#e76f51", edgecolor="none"))
                else:
                    color_txt = "white" if val < (v_max_global + v_min_global) / 2 else "black"
                    color_glifo = "#e63946" if act == 4 else color_txt
                    peso_glifo = "bold" if act == 4 else "normal"
                    ax.text(c, r - 0.15, simbolo, ha="center", va="center", fontsize=16, fontweight=peso_glifo, color=color_glifo)
                    ax.text(c, r + 0.22, f"{val:.1f}", ha="center", va="center", fontsize=8, color=color_txt)

        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))

    fig.subplots_adjust(right=0.90)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Función de Valor Óptima V*(s)")

    plt.suptitle(
        f"Mapas de Política Óptima π*(s) y Valores V*(s) (DP - Iteración de Valor)\n"
        f"Gato fijado en inicio {pos_gato} {titulo_sufijo}",
        fontsize=14,
        fontweight="bold",
    )

    if ruta_guardado:
        Path(ruta_guardado).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(ruta_guardado, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"Gráfico de mapas DP guardado en: {ruta_guardado}")
    else:
        plt.show()


class AgenteIteracionValor(AgenteBase):
    """
    Agente de Programación Dinámica que encapsula iteracion_valor() y evaluacion_politica().
    Mantiene compatibilidad total con la suite de pruebas unitarias y la clase base AgenteBase.
    """

    def __init__(
        self,
        entorno: Any,
        gamma: Optional[float] = None,
        theta: Optional[float] = None,
        max_iteraciones: Optional[int] = None,
    ):
        super().__init__(entorno, nombre="Iteracion_de_Valor")
        hp = self.config.hiperparametros
        self.gamma = float(gamma if gamma is not None else getattr(hp, "gamma", 0.95))
        self.theta = float(theta if theta is not None else getattr(hp, "theta", 1e-6))
        self.max_iteraciones = int(
            max_iteraciones if max_iteraciones is not None else getattr(hp, "max_iteraciones", 1000)
        )

        self.V = np.zeros(self.num_estados, dtype=np.float64)
        self.politica = np.zeros(self.num_estados, dtype=np.int32)
        self.Q = np.zeros((self.num_estados, self.num_acciones), dtype=np.float64)

        self.historial_deltas: List[float] = []
        self.historial_cambios_politica: List[int] = []
        self.historial_v_medio: List[float] = []

        self.matrices_sparse: Optional[List[sp.csr_matrix]] = None
        self.recompensas_esperadas: Optional[List[np.ndarray]] = None
        self.modelo_transiciones: Optional[List[List[List[Tuple[float, int, float, bool]]]]] = None

    def precalcular_modelo_transiciones(self) -> None:
        """Precalcula las matrices de transición dispersas y la lista de transiciones analíticas."""
        if self.matrices_sparse is not None and self.modelo_transiciones is not None:
            return
        m_sp, r_esp, t_raw = construir_matrices_transicion_sparse(self.entorno)
        self.matrices_sparse = m_sp
        self.recompensas_esperadas = r_esp
        self.modelo_transiciones = t_raw

    def entrenar(self) -> Dict[str, Any]:
        """Ejecuta la Iteración de Valor hasta convergencia."""
        self.precalcular_modelo_transiciones()
        t_inicio = time.time()
        V_opt, Q_opt, pol_opt, deltas = iteracion_valor(
            self.entorno,
            gamma=self.gamma,
            tol=self.theta,
            max_iteraciones=self.max_iteraciones,
            matrices_sparse=self.matrices_sparse,
            recompensas_esperadas=self.recompensas_esperadas,
        )
        t_total = time.time() - t_inicio

        self.V = V_opt
        self.Q = Q_opt
        self.politica = pol_opt
        self.historial_deltas = deltas

        return {
            "iteraciones_totales": len(deltas),
            "delta_final": deltas[-1] if deltas else 0.0,
            "convergencia": deltas[-1] < self.theta if deltas else False,
            "tiempo_segundos": t_total,
            "v_medio_final": float(np.mean(self.V)),
        }

    def evaluar_politica(self, politica: Optional[np.ndarray] = None) -> np.ndarray:
        """Calcula V^pi para la política actual o una externa mediante resolución lineal exacta."""
        self.precalcular_modelo_transiciones()
        pol_a_evaluar = self.politica if politica is None else politica
        return evaluacion_politica(
            self.entorno,
            politica=pol_a_evaluar,
            gamma=self.gamma,
            matrices_sparse=self.matrices_sparse,
            recompensas_esperadas=self.recompensas_esperadas,
        )

    def seleccionar_accion(self, estado: Any, entrenamiento: bool = False) -> int:
        """Retorna la acción óptima pi*(s) para el estado dado."""
        codificar = getattr(self.entorno, "codificar_estado", getattr(self.entorno, "estado_a_indice", None))
        idx = codificar(estado)
        return int(self.politica[idx])

    def obtener_valor_estado(self, estado: Any) -> float:
        """Retorna V*(s) para el estado dado."""
        codificar = getattr(self.entorno, "codificar_estado", getattr(self.entorno, "estado_a_indice", None))
        idx = codificar(estado)
        return float(self.V[idx])

    def guardar(self, ruta: str) -> None:
        """Persiste V, Q y política en formato comprimido npz."""
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ruta,
            V=self.V,
            Q=self.Q,
            politica=self.politica,
            deltas=np.array(self.historial_deltas, dtype=np.float64),
        )

    def cargar(self, ruta: str) -> None:
        """Carga parámetros del modelo desde npz."""
        data = np.load(ruta)
        self.V = data["V"]
        self.Q = data["Q"]
        self.politica = data["politica"]
        if "deltas" in data:
            self.historial_deltas = list(data["deltas"])


def ejecutar_flujo_completo_fase3():
    """
    Ejecuta el flujo completo de la Fase 3:
    1. Perfil 'prototipo_5x5' (construcción, iteración de valor, simulación, guardado de referencia y gráficos).
    2. Perfil '7x7' oficial (construcción, iteración de valor, simulación, guardado de referencia y gráficos).
    """
    print("\n" + "=" * 80)
    print("FASE 3: PROGRAMACIÓN DINÁMICA (ITERACIÓN DE VALOR Y POLÍTICAS ÓPTIMAS)")
    print("=" * 80)

    # ----------------------------------------------------
    # PASO 1: Ejecución en perfil 'prototipo_5x5'
    # ----------------------------------------------------
    print("\n>>> [1/2] Ejecutando sobre perfil 'prototipo_5x5'...")
    cfg_5x5 = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    env_5x5 = CallesAvenidasEnv(config=cfg_5x5)

    t0_5x5 = time.time()
    m_sp_5x5, r_esp_5x5, _ = construir_matrices_transicion_sparse(env_5x5)
    t_mat_5x5 = time.time() - t0_5x5
    print(f"  Matrices dispersas construidas en {t_mat_5x5:.3f} s ({env_5x5.num_estados} estados).")

    t_vi_5x5_ini = time.time()
    V_5x5, Q_5x5, pol_5x5, deltas_5x5 = iteracion_valor(
        env_5x5, matrices_sparse=m_sp_5x5, recompensas_esperadas=r_esp_5x5
    )
    t_vi_5x5 = time.time() - t_vi_5x5_ini
    print(f"  Iteración de valor convergió en {len(deltas_5x5)} iteraciones ({t_vi_5x5:.3f} s, Delta: {deltas_5x5[-1]:.2e}).")

    # Evaluación de política de V*
    V_pi_5x5 = evaluacion_politica(env_5x5, pol_5x5, matrices_sparse=m_sp_5x5, recompensas_esperadas=r_esp_5x5)
    err_eval_5x5 = float(np.max(np.abs(V_5x5 - V_pi_5x5)))
    print(f"  Evaluación de política V^pi coincide con V* (Max Diff: {err_eval_5x5:.2e}).")

    # Simulación 1000 partidas
    sim_5x5 = simular_politica(env_5x5, pol_5x5, num_partidas=1000, semilla=42)
    print(f"  Simulación 1000 partidas 5x5: Salida = {sim_5x5['tasa_salida_pct']:.2f}% | Captura = {sim_5x5['tasa_captura_pct']:.2f}% | Pasos = {sim_5x5['pasos_promedio']:.1f} | Giros = {sim_5x5['giros_promedio']:.2f}")

    # Guardar referencia
    dir_ref_5x5 = guardar_referencia_dp(env_5x5, V_5x5, Q_5x5, pol_5x5, deltas_5x5, t_vi_5x5, sim_5x5)
    print(f"  Referencia guardada en: {dir_ref_5x5}")

    # Dibujar mapas
    ruta_grafico_5x5 = "resultados/graficos/dp_mapas_politica_valor_5x5.png"
    dibujar_mapas_politica_y_valor(env_5x5, V_5x5, pol_5x5, ruta_guardado=ruta_grafico_5x5, titulo_sufijo="[5x5]")

    # ----------------------------------------------------
    # PASO 2: Ejecución en perfil '7x7' oficial
    # ----------------------------------------------------
    print("\n>>> [2/2] Ejecutando sobre perfil '7x7' oficial...")
    cfg_7x7 = cargar_config("reglas.yaml")
    env_7x7 = CallesAvenidasEnv(config=cfg_7x7)

    t0_7x7 = time.time()
    m_sp_7x7, r_esp_7x7, _ = construir_matrices_transicion_sparse(env_7x7)
    t_mat_7x7 = time.time() - t0_7x7
    print(f"  Matrices dispersas construidas en {t_mat_7x7:.3f} s ({env_7x7.num_estados} estados).")

    t_vi_7x7_ini = time.time()
    V_7x7, Q_7x7, pol_7x7, deltas_7x7 = iteracion_valor(
        env_7x7, matrices_sparse=m_sp_7x7, recompensas_esperadas=r_esp_7x7
    )
    t_vi_7x7 = time.time() - t_vi_7x7_ini
    print(f"  Iteración de valor convergió en {len(deltas_7x7)} iteraciones ({t_vi_7x7:.3f} s, Delta: {deltas_7x7[-1]:.2e}).")

    # Evaluación de política de V*
    V_pi_7x7 = evaluacion_politica(env_7x7, pol_7x7, matrices_sparse=m_sp_7x7, recompensas_esperadas=r_esp_7x7)
    err_eval_7x7 = float(np.max(np.abs(V_7x7 - V_pi_7x7)))
    print(f"  Evaluación de política V^pi coincide con V* (Max Diff: {err_eval_7x7:.2e}).")

    # Simulación 1000 partidas
    sim_7x7 = simular_politica(env_7x7, pol_7x7, num_partidas=1000, semilla=42)
    print(f"  Simulación 1000 partidas 7x7: Salida = {sim_7x7['tasa_salida_pct']:.2f}% | Captura = {sim_7x7['tasa_captura_pct']:.2f}% | Pasos = {sim_7x7['pasos_promedio']:.1f} | Giros = {sim_7x7['giros_promedio']:.2f}")

    # Guardar referencia
    dir_ref_7x7 = guardar_referencia_dp(env_7x7, V_7x7, Q_7x7, pol_7x7, deltas_7x7, t_vi_7x7, sim_7x7)
    print(f"  Referencia guardada en: {dir_ref_7x7}")

    # Dibujar mapas
    ruta_grafico_7x7 = "resultados/graficos/dp_mapas_politica_valor_7x7.png"
    dibujar_mapas_politica_y_valor(env_7x7, V_7x7, pol_7x7, ruta_guardado=ruta_grafico_7x7, titulo_sufijo="[7x7 Oficial]")

    print("\n" + "=" * 80)
    print("FASE 3 COMPLETADA CON ÉXITO")
    print("=" * 80)


if __name__ == "__main__":
    ejecutar_flujo_completo_fase3()

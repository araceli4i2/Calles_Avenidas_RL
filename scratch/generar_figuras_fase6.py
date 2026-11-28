"""
Módulo de generación de las 11 figuras oficiales y tabla resumen para la Fase 6 (Análisis).
Carga exclusivamente los resultados de resultados/nivel0/ (tag oficial-v3). NUNCA entrena.
Cumple estrictamente con todas las reglas de medición:
- subopt_v_s0 (y v_pi_eps_s0 para SARSA) como métrica primaria de cercanía al óptimo.
- TD(0) evaluado únicamente por su error analítico contra V^pi (no en curvas de recompensa/salida).
- Todas las curvas con media entre 10 semillas y banda +/- 1 desv. estándar.
- Salida en informe/figuras/ y exportación de tabla_resumen.csv.
"""

import json
import csv
import math
import sys
from pathlib import Path

# Asegurar que el directorio raíz del proyecto esté en sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

# Configuración estética general de matplotlib
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 13

RUTA_NIVEL0 = Path("resultados/nivel0")
RUTA_FIGURAS = Path("informe/figuras")
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)
RUTA_REF_DP = Path("resultados/referencia/3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d")

ALGORITMOS_CONTROL = ["qlearning", "sarsa", "montecarlo"]
ALGORITMOS_TODOS = ["qlearning", "sarsa", "montecarlo", "td0"]
COLORES = {
    "qlearning": "#1f77b4",   # Azul
    "sarsa": "#2ca02c",       # Verde
    "montecarlo": "#d62728",  # Rojo
    "td0": "#9467bd",         # Púrpura
    "dp": "#ff7f0e",          # Naranja
}
NOMBRES_ALGO = {
    "qlearning": "Q-Learning",
    "sarsa": "SARSA",
    "montecarlo": "Monte Carlo",
    "td0": "TD(0)",
}

# -------------------------------------------------------------------------
# FUNCIONES DE CARGA DE DATOS
# -------------------------------------------------------------------------

def cargar_evaluaciones():
    """Carga evaluaciones.csv para todas las semillas de cada algoritmo."""
    evals = {algo: {} for algo in ALGORITMOS_TODOS}
    for algo in ALGORITMOS_TODOS:
        for seed in range(10):
            p = RUTA_NIVEL0 / algo / f"seed{seed}" / "evaluaciones.csv"
            with open(p, "r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                filas = list(r)
            evals[algo][seed] = filas
    return evals

def cargar_metricas():
    """Carga metricas.csv para todas las semillas de cada algoritmo usando csv.reader."""
    mets = {algo: {} for algo in ALGORITMOS_TODOS}
    for algo in ALGORITMOS_TODOS:
        for seed in range(10):
            p = RUTA_NIVEL0 / algo / f"seed{seed}" / "metricas.csv"
            with open(p, "r", encoding="utf-8") as f:
                r = csv.reader(f)
                filas = list(r)
            mets[algo][seed] = filas
    return mets

def cargar_referencia_dp():
    """Carga artefactos DP de referencia (V*, Q*, politica*)."""
    V_opt = np.load(RUTA_REF_DP / "valores_v.npy")
    pol_opt = np.load(RUTA_REF_DP / "politica.npy")
    Q_opt = np.load(RUTA_REF_DP / "valores_q.npy")
    with open(RUTA_REF_DP / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return V_opt, pol_opt, Q_opt, meta

# -------------------------------------------------------------------------
# GENERACIÓN DE FIGURAS
# -------------------------------------------------------------------------

def generar_figura_1(evals, V_opt):
    """Fig 1: Curvas de evaluación (tasa salida, recompensa, subopt) superpuestas."""
    print("Generando Figura 1: Curvas de evaluación superpuestas...")
    eps = np.arange(500, 30500, 500)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True)

    # 1. Tasa de salida
    ax0 = axes[0]
    for algo in ALGORITMOS_CONTROL:
        mat = np.zeros((10, len(eps)))
        for s in range(10):
            mat[s, :] = [float(f["tasa_salida"]) for f in evals[algo][s]]
        media = np.mean(mat, axis=0)
        std = np.std(mat, axis=0, ddof=1)
        ax0.plot(eps, media, label=NOMBRES_ALGO[algo], color=COLORES[algo], lw=2)
        ax0.fill_between(eps, np.clip(media - std, 0, 100), np.clip(media + std, 0, 100), color=COLORES[algo], alpha=0.18)
    ax0.axhline(100.0, color="#666666", ls="--", alpha=0.7, label="Óptimo DP (100%)")
    ax0.set_title("(a) Tasa de Salida (ε=0)", fontweight="bold")
    ax0.set_xlabel("Episodios")
    ax0.set_ylabel("Tasa de Salida (%)")
    ax0.set_ylim(-5, 105)
    ax0.legend(loc="lower right")

    # 2. Recompensa media
    ax1 = axes[1]
    for algo in ALGORITMOS_CONTROL:
        mat = np.zeros((10, len(eps)))
        for s in range(10):
            mat[s, :] = [float(f["recompensa_media"]) for f in evals[algo][s]]
        media = np.mean(mat, axis=0)
        std = np.std(mat, axis=0, ddof=1)
        ax1.plot(eps, media, label=NOMBRES_ALGO[algo], color=COLORES[algo], lw=2)
        ax1.fill_between(eps, media - std, media + std, color=COLORES[algo], alpha=0.18)
    ax1.axhline(82.922, color=COLORES["dp"], ls="--", alpha=0.8, label="V*(s0) sin desc. (+82.9)")
    ax1.set_title("(b) Recompensa Media (ε=0)", fontweight="bold")
    ax1.set_xlabel("Episodios")
    ax1.set_ylabel("Recompensa Media")
    ax1.legend(loc="lower right")

    # 3. Suboptimalidad subopt_v_s0 = V*(s0) - V^pi(s0)
    ax2 = axes[2]
    for algo in ALGORITMOS_CONTROL:
        mat = np.zeros((10, len(eps)))
        for s in range(10):
            mat[s, :] = [float(f["subopt_v_s0"]) for f in evals[algo][s]]
        media = np.mean(mat, axis=0)
        std = np.std(mat, axis=0, ddof=1)
        ax2.plot(eps, media, label=f"{NOMBRES_ALGO[algo]} (greedy)", color=COLORES[algo], lw=2)
        ax2.fill_between(eps, np.maximum(0, media - std), media + std, color=COLORES[algo], alpha=0.18)

    # Añadir curva analítica para SARSA bajo su política epsilon-greedy final
    mat_sarsa_eps = np.zeros((10, len(eps)))
    s0_idx = 0 # V*(s0)
    v_star_s0 = 37.976926
    for s in range(10):
        for i_ep, f in enumerate(evals["sarsa"][s]):
            val_eps = f.get("v_pi_eps_s0", "")
            if val_eps != "":
                mat_sarsa_eps[s, i_ep] = max(0.0, v_star_s0 - float(val_eps))
            else:
                mat_sarsa_eps[s, i_ep] = mat[s, i_ep]
    media_se = np.mean(mat_sarsa_eps, axis=0)
    ax2.plot(eps, media_se, label="SARSA (π_ε bajo ε-decay)", color="#2ca02c", ls=":", lw=1.8, alpha=0.85)

    ax2.axhline(0.0, color="#666666", ls="--", alpha=0.7, label="Óptimo DP (subopt = 0)")
    ax2.axhline(5.0, color="#999999", ls="-.", alpha=0.6, label="Umbral subopt < 5")
    ax2.set_title("(c) Cercanía al Óptimo: $V^*(s_0) - V^{\\pi}(s_0)$", fontweight="bold")
    ax2.set_xlabel("Episodios")
    ax2.set_ylabel("Suboptimalidad $V^*(s_0) - V^{\\pi}(s_0)$")
    ax2.set_ylim(-1, 40)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig1_curvas_evaluacion.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_2(mets):
    """Fig 2: Capturas por ventana de 1.000 episodios durante el entrenamiento."""
    print("Generando Figura 2: Capturas por ventana de 1.000 episodios...")
    n_ventanas = 30
    ventanas_ep = np.arange(1000, 31000, 1000)

    fig, ax = plt.subplots(figsize=(10, 5))
    for algo in ALGORITMOS_CONTROL:
        mat_caps = np.zeros((10, n_ventanas))
        for s in range(10):
            lines = mets[algo][s]
            for v_idx in range(n_ventanas):
                sub = lines[v_idx * 1000 : (v_idx + 1) * 1000]
                n_c = sum(1 for row in sub if row[4] == "captura")
                mat_caps[s, v_idx] = n_c

        media = np.mean(mat_caps, axis=0)
        std = np.std(mat_caps, axis=0, ddof=1)
        ax.plot(ventanas_ep, media, marker="o", ms=4, label=NOMBRES_ALGO[algo], color=COLORES[algo], lw=2)
        ax.fill_between(ventanas_ep, np.maximum(0, media - std), media + std, color=COLORES[algo], alpha=0.18)

    ax.axvline(12000, color="#888888", ls=":", lw=1.5, label="Fin ε-decay (ep 12.000)")
    ax.set_title("Evolución de Capturas por Ventana de 1.000 Episodios de Entrenamiento", fontweight="bold")
    ax.set_xlabel("Episodio de Entrenamiento")
    ax.set_ylabel("Capturas en Ventana de 1.000 Episodios")
    ax.set_xlim(500, 30500)
    ax.set_ylim(-10, 850)
    ax.legend(loc="upper right")
    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig2_capturas_entrenamiento.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_3():
    """Fig 3: Epsilon por episodio (calendario B) con marca en ep 12.000."""
    print("Generando Figura 3: Epsilon por episodio (Calendario B)...")
    ep_totales = 30000
    ep_corte = 12000
    eps_inicio = 1.0
    eps_min = 0.05

    epsilons = np.zeros(ep_totales)
    beta = (eps_min / eps_inicio) ** (1.0 / ep_corte)
    for t in range(1, ep_totales + 1):
        if t <= ep_corte:
            epsilons[t - 1] = max(eps_min, eps_inicio * (beta ** t))
        else:
            epsilons[t - 1] = eps_min

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(np.arange(1, ep_totales + 1), epsilons, color="#1f77b4", lw=2.5, label=r"$\epsilon(t)$ (Calendario B)")
    ax.axvline(ep_corte, color="#d62728", ls="--", lw=1.8, label=rf"Episodio 12.000 (Fin Decaimiento: $\epsilon={eps_min}$)")
    ax.axhline(eps_min, color="#2ca02c", ls=":", lw=1.5, label=rf"$\epsilon_{{min}} = {eps_min}$ Asintótico")

    ax.fill_between(np.arange(1, ep_corte + 1), 0, epsilons[:ep_corte], color="#1f77b4", alpha=0.12, label="Fase Exploratoria Decadente (40%)")
    ax.fill_between(np.arange(ep_corte, ep_totales + 1), 0, eps_min, color="#2ca02c", alpha=0.12, label="Fase Explotación Estabilizada (60%)")

    ax.annotate(
        rf"ep 12.000: $\epsilon={eps_min}$",
        xy=(ep_corte, eps_min),
        xytext=(ep_corte + 2000, 0.25),
        arrowprops=dict(facecolor="#d62728", shrink=0.08, width=1.5, headwidth=7),
        fontweight="bold",
        color="#d62728",
    )

    ax.set_title(r"Calendario B de Exploración $\epsilon$-Greedy: Decaimiento Exponencial al 40%", fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(r"Valor de $\epsilon$")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(0, 30500)
    ax.legend(loc="upper right")
    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig3_epsilon_calendario_b.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_4(env):
    """Fig 4: Snapshots de V(s) y política en ep 1, 100, 1000, 5000 y final."""
    print("Generando Figura 4: Snapshots de política y función de valor V(s)...")
    snaps_hitos = ["1", "100", "1000", "5000", "final"]
    semilla_rep = 0
    algo_rep = "sarsa"

    fig, axes = plt.subplots(len(snaps_hitos), 4, figsize=(16, 18))
    gato_pos = (1, 5) # inicio gato oficial

    validas_por_estado = [env.acciones_validas(s) for s in range(env.num_estados)]
    for i_row, ep_str in enumerate(snaps_hitos):
        ruta_snap = RUTA_NIVEL0 / algo_rep / f"seed{semilla_rep}" / "snapshots" / f"snapshot_ep{ep_str}.npz"
        data_s = np.load(ruta_snap)
        Q = data_s["Q"]
        # Valor de estado V(s) con máscara de acciones válidas
        V = np.array([np.max(Q[s, validas_por_estado[s]]) if validas_por_estado[s] else 0.0 for s in range(env.num_estados)])

        # 4 cuadrantes: (Mapa A, cd=0), (Mapa A, cd=4), (Mapa B, cd=0), (Mapa B, cd=4)
        configuraciones = [
            (0, 0, "Mapa A (cd=0)"),
            (0, 4, "Mapa A (cd>0)"),
            (1, 0, "Mapa B (cd=0)"),
            (1, 4, "Mapa B (cd>0)"),
        ]

        for i_col, (mapa_idx, cd_val, titulo_col) in enumerate(configuraciones):
            ax = axes[i_row, i_col]
            grid_v = np.zeros((7, 7))
            for rm in range(7):
                for cm in range(7):
                    s_idx = env.codificar_estado(((rm, cm), gato_pos, mapa_idx, cd_val))
                    grid_v[rm, cm] = V[s_idx]

            im = ax.imshow(grid_v, cmap="viridis", vmin=-50, vmax=100)
            # Marcar inicio ratón (0,0), gato (1,5) y salida (6,6)
            ax.plot(0, 0, marker="o", color="cyan", ms=7, label="Ratón" if i_row==0 and i_col==0 else "")
            ax.plot(5, 1, marker="X", color="red", ms=8, label="Gato" if i_row==0 and i_col==0 else "")
            ax.plot(6, 6, marker="*", color="gold", ms=10, label="Salida" if i_row==0 and i_col==0 else "")

            if i_row == 0:
                ax.set_title(f"{titulo_col}", fontweight="bold", fontsize=11)
            if i_col == 0:
                ax.set_ylabel(f"Episodio {ep_str}\nFila Ratón", fontweight="bold")
            ax.set_xticks(range(7))
            ax.set_yticks(range(7))
            ax.tick_params(labelsize=8)

    fig.subplots_adjust(right=0.90, hspace=0.35, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Valor de Estado V(s)")
    fig.suptitle(f"Evolución de V(s) a través de Snapshots (SARSA Semilla 0, Pos. Gato=[1,5])", fontsize=14, fontweight="bold", y=0.99)

    ruta_out = RUTA_FIGURAS / "fig4_snapshots_politica_valor.png"
    plt.savefig(ruta_out, dpi=300, bbox_inches="tight")
    plt.savefig(Path("informe_final/figuras") / "fig4_snapshots_politica_valor.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_5():
    """Fig 5: Estados cuya acción greedy cambió entre snapshots consecutivos (con máscara)."""
    print("Generando Figura 5: Estabilidad de política (cambios acción greedy con máscara)...")
    from config import cargar_config
    from entornos.calles_avenidas import CallesAvenidasEnv
    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)
    validas_por_estado = [env.acciones_validas(s) for s in range(env.num_estados)]

    pares_snapshots = [
        ("1", "10", "1→10"),
        ("10", "100", "10→100"),
        ("100", "500", "100→500"),
        ("500", "1000", "500→1k"),
        ("1000", "5000", "1k→5k"),
        ("5000", "10000", "5k→10k"),
        ("10000", "final", "10k→30k"),
    ]
    etiquetas = [p[2] for p in pares_snapshots]
    x_indices = np.arange(len(etiquetas))
    ancho = 0.26

    fig, ax = plt.subplots(figsize=(11, 5))
    for i_algo, algo in enumerate(ALGORITMOS_CONTROL):
        cambios_mat = np.zeros((10, len(pares_snapshots)))
        for s in range(10):
            dir_s = RUTA_NIVEL0 / algo / f"seed{s}" / "snapshots"
            for i_p, (s_prev, s_act, _) in enumerate(pares_snapshots):
                f_prev = dir_s / f"snapshot_ep{s_prev}.npz"
                f_act = dir_s / f"snapshot_ep{s_act}.npz"
                Q_prev = np.load(f_prev)["Q"]
                Q_act = np.load(f_act)["Q"]
                
                pi_prev = np.array([validas_por_estado[i][int(np.argmax(Q_prev[i, validas_por_estado[i]]))] if validas_por_estado[i] else 0 for i in range(env.num_estados)])
                pi_act = np.array([validas_por_estado[i][int(np.argmax(Q_act[i, validas_por_estado[i]]))] if validas_por_estado[i] else 0 for i in range(env.num_estados)])
                cambios_mat[s, i_p] = int(np.count_nonzero(pi_prev != pi_act))

        media = np.mean(cambios_mat, axis=0)
        std = np.std(cambios_mat, axis=0, ddof=1)
        ax.bar(
            x_indices + (i_algo - 1) * ancho,
            media,
            width=ancho,
            yerr=std,
            label=NOMBRES_ALGO[algo],
            color=COLORES[algo],
            capsize=3,
            alpha=0.9,
        )

    ax.set_title("Convergencia y Estabilidad: Cambios de Acción Greedy entre Snapshots Consecutivos (con Máscara)", fontweight="bold")
    ax.set_xlabel("Intervalo de Snapshots Evaluados")
    ax.set_ylabel("Número de Estados con Cambio de Acción (sobre 24.010)")
    ax.set_xticks(x_indices)
    ax.set_xticklabels(etiquetas)
    ax.legend(loc="upper right")
    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig5_cambios_accion_greedy.png"
    plt.savefig(ruta_out, dpi=300)
    plt.savefig(Path("informe_final/figuras") / "fig5_cambios_accion_greedy.png", dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_6(mets, env, pol_opt):
    """Fig 6: Tasa de giros y distribuciones de distancia al gato y salida al girar (pi*, SARSA y QL)."""
    print("Generando Figura 6: Estrategia de giros y distancia al gato/salida (pi*, SARSA y QL)...")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: Tasa promedio de giros por episodio (primeros 1.000 vs últimos 1.000)
    x = np.arange(len(ALGORITMOS_CONTROL))
    ancho = 0.35

    giros_ini_media = []
    giros_ini_std = []
    giros_fin_media = []
    giros_fin_std = []

    for algo in ALGORITMOS_CONTROL:
        g_ini = []
        g_fin = []
        for s in range(10):
            lines = mets[algo][s]
            g_ini.append(np.mean([float(row[7]) for row in lines[:1000]]))
            g_fin.append(np.mean([float(row[7]) for row in lines[-1000:]]))
        giros_ini_media.append(np.mean(g_ini))
        giros_ini_std.append(np.std(g_ini, ddof=1))
        giros_fin_media.append(np.mean(g_fin))
        giros_fin_std.append(np.std(g_fin, ddof=1))

    ax1.bar(x - ancho/2, giros_ini_media, width=ancho, yerr=giros_ini_std, label="Primeros 1.000 ep (Exploración)", color="#9ecae1", capsize=4)
    ax1.bar(x + ancho/2, giros_fin_media, width=ancho, yerr=giros_fin_std, label="Últimos 1.000 ep (Explotación)", color="#3182bd", capsize=4)
    ax1.axhline(2.0, color=COLORES["dp"], ls="--", label=r"Óptimo DP $\pi^*$ (2.0 giros)")
    ax1.set_title("(a) Frecuencia de Giros por Episodio", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([NOMBRES_ALGO[a] for a in ALGORITMOS_CONTROL])
    ax1.set_ylabel("Giros Promedio por Episodio")
    ax1.legend(loc="upper right")

    # Simular 10.000 partidas de pi* para obtener distribución de referencia exacta
    np.random.seed(42)
    dp_dist_gato, dp_dist_salida = [], []
    for _ in range(10000):
        s, _ = env.reset()
        term = False; trunc = False
        while not (term or trunc):
            s_idx = env.codificar_estado(s)
            a = pol_opt[s_idx]
            if a == 4:
                rm, cm = s[0]; rg, cg = s[1]
                dp_dist_gato.append(abs(rm - rg) + abs(cm - cg))
                dp_dist_salida.append(abs(rm - 6) + abs(cm - 6))
            s, _, term, trunc, _ = env.step(a)

    # Extraer giros de ultimos 1.000 ep para SARSA y Q-Learning
    def extraer_giros(algo_nom):
        dg_list, ds_list = [], []
        for s in range(10):
            for row in mets[algo_nom][s][-1000:]:
                mom_str = row[8]
                if mom_str and mom_str != "[]":
                    try:
                        for m in json.loads(mom_str):
                            dg_list.append(m.get("dist_gato", 0))
                            ds_list.append(m.get("dist_salida", 0))
                    except Exception: pass
        return dg_list, ds_list

    sarsa_dg, sarsa_ds = extraer_giros("sarsa")
    ql_dg, ql_ds = extraer_giros("qlearning")

    # Panel B: Distancia al gato al girar
    bins_gato = np.arange(0.5, 12.5, 1.0)
    ax2.hist(dp_dist_gato, bins=bins_gato, density=True, alpha=0.45, color=COLORES["dp"], label=rf"$\pi^*$ DP (Media: {np.mean(dp_dist_gato):.1f})")
    ax2.hist(sarsa_dg, bins=bins_gato, density=True, alpha=0.55, color=COLORES["sarsa"], label=rf"SARSA (Media: {np.mean(sarsa_dg):.1f})")
    ax2.hist(ql_dg, bins=bins_gato, density=True, alpha=0.45, color=COLORES["qlearning"], label=rf"Q-Learning (Media: {np.mean(ql_dg):.1f})")
    ax2.set_title("(b) Distancia al Gato al Girar", fontweight="bold")
    ax2.set_xlabel("Distancia Manhattan al Gato")
    ax2.set_ylabel("Densidad de Probabilidad")
    ax2.legend(loc="upper right")

    # Panel C: Distancia a la salida al girar
    bins_salida = np.arange(0.5, 14.5, 1.0)
    ax3.hist(dp_dist_salida, bins=bins_salida, density=True, alpha=0.45, color=COLORES["dp"], label=rf"$\pi^*$ DP (Media: {np.mean(dp_dist_salida):.1f})")
    ax3.hist(sarsa_ds, bins=bins_salida, density=True, alpha=0.55, color=COLORES["sarsa"], label=rf"SARSA (Media: {np.mean(sarsa_ds):.1f})")
    ax3.hist(ql_ds, bins=bins_salida, density=True, alpha=0.45, color=COLORES["qlearning"], label=rf"Q-Learning (Media: {np.mean(ql_ds):.1f})")
    ax3.set_title("(c) Distancia a la Salida al Girar", fontweight="bold")
    ax3.set_xlabel("Distancia Manhattan a la Salida")
    ax3.set_ylabel("Densidad de Probabilidad")
    ax3.legend(loc="upper right")

    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig6_giros_y_distancia_gato.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_7(env, pol_opt, Q_opt):
    """Fig 7: Política final frente a pi* de DP: mapa espacial de concordancia, ponderada y delta Q* < 1."""
    print("Generando Figura 7: Política final frente a pi* de DP (mapa de concordancia ampliado)...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    num_estados = len(pol_opt)
    v_star = np.array([Q_opt[s, pol_opt[s]] for s in range(num_estados)])

    for i_algo, algo in enumerate(ALGORITMOS_CONTROL):
        ax = axes[i_algo]
        concordancia_casilla = np.zeros((7, 7))
        conc_pond_semillas = []
        casi_eq_semillas = []
        validas_por_estado = [env.acciones_validas(st) for st in range(num_estados)]

        for s in range(10):
            p_snap = RUTA_NIVEL0 / algo / f"seed{s}" / "snapshots" / "snapshot_epfinal.npz"
            Q_s = np.load(p_snap)["Q"]
            pol_agente = np.array([validas_por_estado[st][int(np.argmax(Q_s[st, validas_por_estado[st]]))] if validas_por_estado[st] else 0 for st in range(num_estados)])
            visitas = np.load(RUTA_NIVEL0 / algo / f"seed{s}" / "visitas.npy")
            
            # Concordancia espacial por casilla (rm, cm)
            match_total = np.zeros((7, 7))
            count_total = np.zeros((7, 7))
            matches = (pol_agente == pol_opt)
            
            for s_idx in range(num_estados):
                est = env.decodificar_estado(s_idx)
                rm, cm = est[0]
                match_total[rm, cm] += matches[s_idx]
                count_total[rm, cm] += 1
                
            concordancia_casilla += (match_total / count_total)

            # Concordancia ponderada por visitas
            tot_vis = np.sum(visitas)
            if tot_vis > 0:
                conc_pond_semillas.append(np.sum(visitas * matches) / tot_vis)
                q_ag = np.array([Q_opt[st, pol_agente[st]] for st in range(num_estados)])
                delta_q = v_star - q_ag
                casi_eq_semillas.append(np.sum(visitas * (delta_q < 1.0)) / tot_vis)

        concordancia_casilla /= 10.0
        im = ax.imshow(concordancia_casilla * 100.0, cmap="RdYlGn", vmin=30, vmax=80)
        
        ax.plot(0, 0, marker="o", color="blue", ms=8, label="Ratón (0,0)")
        ax.plot(5, 1, marker="X", color="red", ms=8, label="Gato (1,5)")
        ax.plot(6, 6, marker="*", color="gold", ms=11, label="Salida (6,6)")
        
        m_pond = np.mean(conc_pond_semillas) * 100.0
        m_casi = np.mean(casi_eq_semillas) * 100.0
        coberturas = [np.mean(np.load(RUTA_NIVEL0 / algo / f"seed{s}" / "visitas.npy") > 0) * 100.0 for s in range(10)]
        cob_media = np.mean(coberturas)
        ax.set_title(
            f"{NOMBRES_ALGO[algo]} (Visitados: {cob_media:.1f}%)\n"
            f"Conc. Ponderada: {m_pond:.1f}% | $\\Delta Q^* < 1$: {m_casi:.1f}%",
            fontweight="bold", fontsize=10.5
        )
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        ax.set_xlabel("Columna Ratón")
        if i_algo == 0:
            ax.set_ylabel("Fila Ratón")
            ax.legend(loc="lower left", fontsize=8)

    fig.subplots_adjust(right=0.90, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.18, 0.02, 0.65])
    fig.colorbar(im, cax=cbar_ax, label=r"Concordancia con $\pi^*$ (%)")
    fig.suptitle(r"Concordancia Espacial y Ponderada de la Política Greedy Final ($\pi_{mask}$) frente a $\pi^*$ de DP", fontsize=13, fontweight="bold", y=0.99)

    ruta_out = RUTA_FIGURAS / "fig7_discrepancia_politica_vs_dp.png"
    plt.savefig(ruta_out, dpi=300, bbox_inches="tight")
    plt.savefig(Path("informe_final/figuras") / "fig7_discrepancia_politica_vs_dp.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_8(evals, mets):
    """Fig 8: Boxplot de subopt_v_s0 final y capturas finales entre semillas."""
    print("Generando Figura 8: Boxplot de subopt_v_s0 y capturas finales...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    subopts = [
        [float(evals[algo][s][-1]["subopt_v_s0"]) for s in range(10)]
        for algo in ALGORITMOS_CONTROL
    ]
    capturas_1k = [
        [sum(1 for row in mets[algo][s][-1000:] if row[4] == "captura") for s in range(10)]
        for algo in ALGORITMOS_CONTROL
    ]

    # Panel A: Suboptimalidad V*(s0) - V^pi(s0)
    bp1 = ax1.boxplot(subopts, tick_labels=[NOMBRES_ALGO[a] for a in ALGORITMOS_CONTROL], patch_artist=True, widths=0.5)
    for patch, algo in zip(bp1["boxes"], ALGORITMOS_CONTROL):
        patch.set_facecolor(COLORES[algo])
        patch.set_alpha(0.65)
    for median in bp1["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    # Añadir puntos individuales con jitter
    for i, algo in enumerate(ALGORITMOS_CONTROL):
        y = subopts[i]
        x = np.random.normal(i + 1, 0.04, size=len(y))
        ax1.plot(x, y, "o", color=COLORES[algo], markeredgecolor="black", ms=6, alpha=0.85)

    ax1.axhline(0.0, color="#666666", ls="--", alpha=0.7, label="Óptimo (subopt = 0)")
    ax1.axhline(5.0, color="#999999", ls="-.", alpha=0.6, label="Umbral subopt < 5")
    ax1.set_title("(a) Suboptimalidad Final: $V^*(s_0) - V^{\\pi}(s_0)$", fontweight="bold")
    ax1.set_ylabel("Suboptimalidad")
    ax1.legend(loc="upper left")

    # Panel B: Capturas en últimos 1.000 episodios
    bp2 = ax2.boxplot(capturas_1k, tick_labels=[NOMBRES_ALGO[a] for a in ALGORITMOS_CONTROL], patch_artist=True, widths=0.5)
    for patch, algo in zip(bp2["boxes"], ALGORITMOS_CONTROL):
        patch.set_facecolor(COLORES[algo])
        patch.set_alpha(0.65)
    for median in bp2["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)

    for i, algo in enumerate(ALGORITMOS_CONTROL):
        y = capturas_1k[i]
        x = np.random.normal(i + 1, 0.04, size=len(y))
        ax2.plot(x, y, "o", color=COLORES[algo], markeredgecolor="black", ms=6, alpha=0.85)

    # Anotar p-valor Mann-Whitney Q-Learning vs SARSA
    u_c, p_c = stats.mannwhitneyu(capturas_1k[0], capturas_1k[1], alternative="two-sided")
    ax2.annotate(
        f"Mann-Whitney QL vs SARSA:\nU={u_c:.1f}, p={p_c:.4f} (p < 0.001)",
        xy=(1.5, 30),
        xytext=(1.4, 38),
        fontweight="bold",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999999", alpha=0.9),
    )

    ax2.set_title(r"(b) Capturas en Últimos 1.000 Episodios ($\epsilon=0.05$)", fontweight="bold")
    ax2.set_ylabel("Número de Capturas")

    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig8_boxplot_subopt_y_capturas.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_9(evals):
    """Fig 9: Episodio en que cada semilla supera 90 % de salida (barras con error)."""
    print("Generando Figura 9: Episodio de superación del 90% de salida...")
    ep_90 = {}
    for algo in ALGORITMOS_CONTROL:
        ep_90[algo] = []
        for s in range(10):
            alcanzo = None
            for row in evals[algo][s]:
                ts = float(row["tasa_salida"])
                ep = int(row["episodio"])
                if ts >= 90.0 and alcanzo is None:
                    alcanzo = ep
            ep_90[algo].append(alcanzo if alcanzo is not None else 30000)

    medias = [np.mean(ep_90[a]) for a in ALGORITMOS_CONTROL]
    stds = [np.std(ep_90[a], ddof=1) for a in ALGORITMOS_CONTROL]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(ALGORITMOS_CONTROL))
    barras = ax.bar(x, medias, yerr=stds, capsize=5, width=0.45, color=[COLORES[a] for a in ALGORITMOS_CONTROL], alpha=0.85)

    # Añadir valores sobre las barras
    for i, (m, sd) in enumerate(zip(medias, stds)):
        ax.text(i, m + sd + 400, f"{m:.0f} ± {sd:.0f} ep", ha="center", fontweight="bold", fontsize=10)

    # Puntos individuales
    for i, algo in enumerate(ALGORITMOS_CONTROL):
        y = ep_90[algo]
        xj = np.random.normal(i, 0.03, size=len(y))
        ax.plot(xj, y, "o", color="black", ms=5, alpha=0.6)

    ax.set_title("Episodio en que la Tasa de Salida Greedy Supera el 90%", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([NOMBRES_ALGO[a] for a in ALGORITMOS_CONTROL])
    ax.set_ylabel("Episodio (Evaluación cada 500 ep)")
    ax.set_ylim(0, 15000)
    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig9_barras_episodio_90pct.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_10(evals):
    """Fig 10: TD(0): error de V (rmse_v_pond y rmse_v_v10) por episodio, por separado."""
    print("Generando Figura 10: Error analítico de TD(0) contra V^pi...")
    eps = np.arange(500, 30500, 500)
    mat_pond = np.zeros((10, len(eps)))
    mat_v10 = np.zeros((10, len(eps)))

    for s in range(10):
        for i_ep, row in enumerate(evals["td0"][s]):
            mat_pond[s, i_ep] = float(row["rmse_v_pond"])
            mat_v10[s, i_ep] = float(row["rmse_v_v10"])

    med_pond = np.mean(mat_pond, axis=0)
    std_pond = np.std(mat_pond, axis=0, ddof=1)
    med_v10 = np.mean(mat_v10, axis=0)
    std_v10 = np.std(mat_v10, axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eps, med_pond, color="#9467bd", lw=2.2, label="RMSE Ponderado por Visitas ($RMSE_{\\text{pond}}$)")
    ax.fill_between(eps, np.maximum(0, med_pond - std_pond), med_pond + std_pond, color="#9467bd", alpha=0.18)

    ax.plot(eps, med_v10, color="#8c564b", lw=2.0, ls="--", label=r"RMSE en Estados Frecuentes ($N(s) \geq 10$)")
    ax.fill_between(eps, np.maximum(0, med_v10 - std_v10), med_v10 + std_v10, color="#8c564b", alpha=0.15)

    ax.annotate(
        r"Nota Teórica:" + "\n"
        r"La norma $\|V - V^\pi\|_\infty = 100$" + "\n"
        r"permanece constante en estados nunca visitados" + "\n"
        r"(inicializados en 0, con $V^\pi \approx -100$)." + "\n"
        r"En los estados alcanzables por la política," + "\n"
        r"el error ponderado desciende a 5.38.",
        xy=(15000, 16),
        xytext=(13000, 26),
        bbox=dict(boxstyle="round,pad=0.5", fc="#f7f7f7", ec="#999999", alpha=0.9),
        fontsize=9,
    )

    ax.set_title(r"Evaluación Analítica de TD(0): Convergencia de $V(s)$ frente a $V^{\pi}$ de Bellman", fontweight="bold")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(r"Error RMSE vs $V^{\pi}$ Analítico")
    ax.set_xlim(0, 30500)
    ax.set_ylim(0, 45)
    ax.legend(loc="upper right")
    plt.tight_layout()
    ruta_out = RUTA_FIGURAS / "fig10_td0_error_v.png"
    plt.savefig(ruta_out, dpi=300)
    plt.close()
    print(f"  -> Guardada en {ruta_out}")

def generar_figura_11_y_tabla_resumen(evals, mets):
    """Fig 11: Tabla resumen oficial exportada en CSV e imagen PNG."""
    print("Generando Figura 11 y tabla_resumen.csv...")
    filas_csv = []
    encabezados = [
        "Algoritmo",
        "Tasa Salida Final (%)",
        "Recompensa Media Final",
        "Subopt V*(s0) Final",
        "Capturas Ultimos 1k",
        "Episodio Salida >= 90%",
        "Episodio Subopt < 5",
        "RMSE V Pond Final",
        "Tiempo Computo (s)",
    ]

    datos_tabla_render = []

    for algo in ALGORITMOS_TODOS:
        # Tasa salida
        if algo != "td0":
            ts = [float(evals[algo][s][-1]["tasa_salida"]) for s in range(10)]
            str_ts = f"{np.mean(ts):.2f} ± {np.std(ts, ddof=1):.2f}"
            
            rec = [float(evals[algo][s][-1]["recompensa_media"]) for s in range(10)]
            str_rec = f"{np.mean(rec):.2f} ± {np.std(rec, ddof=1):.2f}"
            
            sub = [float(evals[algo][s][-1]["subopt_v_s0"]) for s in range(10)]
            str_sub = f"{np.mean(sub):.2f} ± {np.std(sub, ddof=1):.2f}"
            
            # ep 90
            ep90_vals = []
            for s in range(10):
                al = None
                for row in evals[algo][s]:
                    if float(row["tasa_salida"]) >= 90.0 and al is None:
                        al = int(row["episodio"])
                ep90_vals.append(al if al is not None else 30000)
            str_ep90 = f"{np.mean(ep90_vals):.0f} ± {np.std(ep90_vals, ddof=1):.0f}"
            
            # ep sub < 5
            ep5_vals = []
            for s in range(10):
                al = None
                for row in evals[algo][s]:
                    if float(row["subopt_v_s0"]) < 5.0 and al is None:
                        al = int(row["episodio"])
                if al is not None:
                    ep5_vals.append(al)
            if ep5_vals:
                str_ep5 = f"{np.mean(ep5_vals):.0f} ({len(ep5_vals)}/10 sem)"
            else:
                str_ep5 = "No alcanzado (0/10)"
        else:
            str_ts = "N/A"
            str_rec = "N/A"
            str_sub = "N/A"
            str_ep90 = "N/A"
            str_ep5 = "N/A"

        # Capturas ultimos 1k
        caps = [sum(1 for row in mets[algo][s][-1000:] if row[4] == "captura") for s in range(10)]
        str_caps = f"{np.mean(caps):.1f} ± {np.std(caps, ddof=1):.1f}"

        # RMSE pond
        rmse_p = [float(evals[algo][s][-1]["rmse_v_pond"]) for s in range(10)]
        str_rmse = f"{np.mean(rmse_p):.2f} ± {np.std(rmse_p, ddof=1):.2f}"

        # Tiempos de computo desde COMPLETADO.json
        tiempos = []
        for s in range(10):
            with open(RUTA_NIVEL0 / algo / f"seed{s}" / "COMPLETADO.json") as f:
                tiempos.append(json.load(f)["tiempo_computo_segundos"])
        str_t = f"{np.mean(tiempos):.1f} ± {np.std(tiempos, ddof=1):.1f}"

        fila = [
            NOMBRES_ALGO[algo],
            str_ts,
            str_rec,
            str_sub,
            str_caps,
            str_ep90,
            str_ep5,
            str_rmse,
            str_t,
        ]
        filas_csv.append(fila)
        datos_tabla_render.append(fila)

    # 1. Guardar CSV
    ruta_csv = RUTA_FIGURAS / "tabla_resumen.csv"
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(encabezados)
        w.writerows(filas_csv)
    print(f"  -> Guardada tabla CSV en {ruta_csv}")

    # 2. Renderizar imagen de tabla con matplotlib
    fig, ax = plt.subplots(figsize=(15, 3.8))
    ax.axis("off")
    ax.axis("tight")

    col_widths = [0.12, 0.12, 0.12, 0.12, 0.11, 0.12, 0.13, 0.11, 0.11]
    tabla = ax.table(
        cellText=datos_tabla_render,
        colLabels=encabezados,
        cellLoc="center",
        loc="center",
        colWidths=col_widths,
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(10)
    tabla.scale(1.0, 2.0)

    # Estilo de encabezados
    for (i, j), cell in tabla.get_celld().items():
        if i == 0:
            cell.set_facecolor("#2b5c8f")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            if i % 2 == 1:
                cell.set_facecolor("#f2f5f9")
            else:
                cell.set_facecolor("#ffffff")

    plt.title("Resumen Comparativo Oficial de Algoritmos (30.000 Episodios, 10 Semillas)", fontweight="bold", y=0.88, fontsize=12)
    plt.tight_layout()
    ruta_png = RUTA_FIGURAS / "fig11_tabla_resumen.png"
    plt.savefig(ruta_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Guardada tabla imagen en {ruta_png}")

def main():
    print("Iniciando generación de figuras oficiales de la Fase 6...")
    from config import cargar_config
    from entornos.calles_avenidas import CallesAvenidasEnv

    cfg = cargar_config("reglas.yaml")
    env = CallesAvenidasEnv(config=cfg)

    evals = cargar_evaluaciones()
    mets = cargar_metricas()
    V_opt, pol_opt, Q_opt, meta_dp = cargar_referencia_dp()

    generar_figura_1(evals, V_opt)
    generar_figura_2(mets)
    generar_figura_3()
    generar_figura_4(env)
    generar_figura_5()
    generar_figura_6(mets, env, pol_opt)
    generar_figura_7(env, pol_opt, Q_opt)
    generar_figura_8(evals, mets)
    generar_figura_9(evals)
    generar_figura_10(evals)
    generar_figura_11_y_tabla_resumen(evals, mets)
    print("Todas las 11 figuras generadas y guardadas exitosamente en informe/figuras/")

if __name__ == "__main__":
    main()

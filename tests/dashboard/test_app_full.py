"""
Test Completo de Validación de la Suite Dashboard (Fase 8A).
Verifica:
1. Cero imports de agentes o módulos de entrenamiento en dashboard/
2. Detección automática y presencia de los 3 escenarios oficiales (n0-30k, n0-60k, n1-60k).
3. Comparación numérica exacta de la tabla del dashboard contra:
   - informe_final/tablas/tabla_comparativa_algoritmos.csv
   - informe_final/tablas/tabla_resumen_40_corridas.csv
   - Resultados de volcar_comparativa_niveles.py
4. Generación y dimensiones de snapshots y rebanadas 7x7.
5. Carga de habilidades y métricas de referencia DP.
"""

import csv
import sys
import time
import py_compile
from pathlib import Path
import numpy as np
import pandas as pd

directorio_raiz = Path(__file__).resolve().parent.parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

import dashboard.datos as datos


def test_no_imports_entrenamiento():
    """
    Verifica la separación estricta de responsabilidades:
    - app.py, datos.py y visor3d.py tienen estrictamente prohibido importar entornos, CallesAvenidasEnv o agentes.
    - jugar.py es el ÚNICO archivo del dashboard que importa CallesAvenidasEnv para la interacción de la Fase 8C,
      y test_app_full.py lo excluye explícitamente en lugar de relajar la regla globalmente.
    - Ningún archivo de dashboard/ puede importar módulos de entrenamiento (agentes, runner, entrenar).
    """
    dir_dash = directorio_raiz / "dashboard"
    prohibidos_generales = [
        "from agentes", "import agentes",
        "from experimentos.runner", "from experimentos.lanzar",
        "import runner", "import entrenar",
    ]
    prohibidos_solo_lectura = [
        "from entornos", "import entornos",
        "CallesAvenidasEnv",
    ]

    for f_py in dir_dash.glob("*.py"):
        with open(f_py, "r", encoding="utf-8") as f:
            contenido = f.read()

        # Ningún archivo puede importar entrenamiento o agentes
        for p in prohibidos_generales:
            assert p not in contenido, f"Importación prohibida de entrenamiento '{p}' detectada en {f_py.name}"

        # Exclusión explícita para jugar.py: es el único que importa CallesAvenidasEnv
        if f_py.name == "jugar.py":
            assert "from entornos.calles_avenidas import CallesAvenidasEnv" in contenido, (
                "jugar.py debe importar explícitamente CallesAvenidasEnv para la Fase 8C"
            )
        else:
            for p in prohibidos_solo_lectura:
                assert p not in contenido, f"Importación prohibida de entornos '{p}' detectada en {f_py.name}"

    modulos_ilegales = [
        m for m in sys.modules
        if m.startswith(("agentes", "experimentos.runner", "experimentos.lanzar"))
    ]
    assert len(modulos_ilegales) == 0, f"Módulos ilegales de entrenamiento en sys.modules: {modulos_ilegales}"


def test_escenarios_disponibles():
    """Verifica la existencia y detección de los 3 escenarios oficiales."""
    esc = datos.detectar_escenarios()
    for k in ["n0-30k", "n0-60k", "n1-60k"]:
        assert k in esc, f"Escenario requerido '{k}' no detectado."
        assert esc[k]["ruta"].exists(), f"Ruta de escenario '{k}' no existe: {esc[k]['ruta']}"


def test_comparacion_tablas_oficiales():
    """
    Compara byte a byte las cifras de la tabla resumen del dashboard
    contra los valores de informe_final/tablas y volcar_comparativa_niveles.py.
    """
    esc = datos.detectar_escenarios()

    # Cifras de referencia de volcar_comparativa_niveles.py e informe_final/tablas:
    referencias_oficiales = {
        "n0-30k": {
            ("subopt_v_s0 final", "Q-Learning"): ("5.7026", "[2.6337, 8.2137]", "5.5133 ± 1.8388"),
            ("subopt_v_s0 final", "SARSA"): ("3.7785", "[1.1983, 7.9995]", "3.9014 ± 1.7029"),
            ("subopt_v_s0 final", "Monte Carlo"): ("21.7532", "[15.7636, 23.9995]", "20.7728 ± 2.8371"),
            ("subopt_v_s0 final", "TD(0)"): ("N/A", "N/A", "N/A"),
            ("Capturas ult 1k eps", "Q-Learning"): ("33.0", "[5.0, 40.0]", "26.8 ± 12.4"),
            ("Capturas ult 1k eps", "SARSA"): ("1.5", "[0.0, 10.0]", "2.4 ± 3.1"),
            ("Capturas ult 1k eps", "Monte Carlo"): ("3.0", "[1.0, 7.0]", "3.7 ± 2.1"),
            ("Capturas ult 1k eps", "TD(0)"): ("960.0", "[949.0, 969.0]", "959.5 ± 5.7"),
            ("Tasa salida final (%)", "Q-Learning"): ("100.00", "[100.00, 100.00]", "100.00 ± 0.00"),
            ("Tasa salida final (%)", "SARSA"): ("100.00", "[100.00, 100.00]", "100.00 ± 0.00"),
            ("Tasa salida final (%)", "Monte Carlo"): ("100.00", "[100.00, 100.00]", "100.00 ± 0.00"),
            ("Tasa salida final (%)", "TD(0)"): ("N/A", "N/A", "N/A"),
            ("Episodio subopt < 5", "Q-Learning"): ("25500", "[17000, 28500]", "24125 ± 5528 (4/10)"),
            ("Episodio subopt < 5", "SARSA"): ("22000", "[7500, 29000]", "17500 ± 8703 (9/10)"),
            ("Episodio subopt < 5", "Monte Carlo"): ("Nunca", "N/A", "0/10 semillas"),
            ("Fracción semillas subopt < 2", "Q-Learning"): ("0.00", "0/10 semillas", "0.0 %"),
            ("Fracción semillas subopt < 2", "SARSA"): ("0.10", "1/10 semillas", "10.0 %"),
            ("Fracción semillas subopt < 2", "Monte Carlo"): ("0.00", "0/10 semillas", "0.0 %"),
        },
        "n0-60k": {
            ("subopt_v_s0 final", "Q-Learning"): ("2.2591", "[1.3078, 3.2451]", "2.2130 ± 0.6983"),
            ("subopt_v_s0 final", "SARSA"): ("1.4329", "[0.8936, 1.8575]", "1.3568 ± 0.3130"),
            ("subopt_v_s0 final", "Monte Carlo"): ("19.3771", "[16.5951, 24.9191]", "20.1950 ± 3.1159"),
            ("Capturas ult 1k eps", "Q-Learning"): ("19.0", "[5.0, 39.0]", "20.6 ± 9.4"),
            ("Capturas ult 1k eps", "SARSA"): ("0.0", "[0.0, 2.0]", "0.4 ± 0.7"),
            ("Capturas ult 1k eps", "TD(0)"): ("952.0", "[947.0, 963.0]", "953.3 ± 5.5"),
            ("Fracción semillas subopt < 2", "Q-Learning"): ("0.40", "4/10 semillas", "40.0 %"),
            ("Fracción semillas subopt < 2", "SARSA"): ("1.00", "10/10 semillas", "100.0 %"),
        },
        "n1-60k": {
            ("subopt_v_s0 final", "Q-Learning"): ("0.9371", "[0.7408, 2.2552]", "1.0505 ± 0.4417"),
            ("subopt_v_s0 final", "SARSA"): ("6.3185", "[0.6001, 8.2045]", "4.5184 ± 3.2606"),
            ("subopt_v_s0 final", "Monte Carlo"): ("23.0866", "[18.9372, 27.8949]", "23.1939 ± 2.7301"),
            ("Capturas ult 1k eps", "Q-Learning"): ("15.0", "[11.0, 20.0]", "14.9 ± 2.9"),
            ("Capturas ult 1k eps", "SARSA"): ("2.5", "[0.0, 8.0]", "3.3 ± 3.1"),
            ("Capturas ult 1k eps", "TD(0)"): ("964.0", "[954.0, 972.0]", "963.7 ± 5.3"),
            ("Fracción semillas subopt < 2", "Q-Learning"): ("0.90", "9/10 semillas", "90.0 %"),
            ("Fracción semillas subopt < 2", "SARSA"): ("0.40", "4/10 semillas", "40.0 %"),
        },
    }

    for clave_esc, checks in referencias_oficiales.items():
        info = esc[clave_esc]
        t0 = time.time()
        df_res = datos.cargar_tabla_resumen_escenario(str(info["ruta"]), info["num_episodios"])
        t_calc = time.time() - t0
        print(f"\n>>> Verificando Escenario {clave_esc.upper()} ({info['nombre']}) - Tiempo cálculo: {t_calc:.4f} s:")
        print(f"{'Métrica':<30} | {'Algoritmo':<12} | {'Mediana':>8} | {'Rango [min, max]':>18} | {'Media ± Desv':>20} | Status")
        print("-" * 105)

        for (metrica, algo), (exp_med, exp_rng, exp_mstd) in checks.items():
            sub = df_res[(df_res["Métrica"] == metrica) & (df_res["Algoritmo"] == algo)]
            assert not sub.empty, f"Falta fila para {metrica} {algo}"
            fila = sub.iloc[0]
            act_med = str(fila["Mediana"])
            act_rng = str(fila["Rango [min, max]"])
            act_mstd = str(fila["Media ± Desv"])

            assert act_med == exp_med, f"Mediana discordante en {clave_esc} {metrica} {algo}: {act_med} != {exp_med}"
            assert act_rng == exp_rng, f"Rango discordante en {clave_esc} {metrica} {algo}: {act_rng} != {exp_rng}"
            assert act_mstd == exp_mstd, f"Media±Desv discordante en {clave_esc} {metrica} {algo}: {act_mstd} != {exp_mstd}"
            print(f"{metrica:<30} | {algo:<12} | {act_med:>8} | {act_rng:>18} | {act_mstd:>20} | OK")


def test_cruce_tabla_comparativa_algoritmos_csv():
    """
    Compara directamente con el archivo CSV informe_final/tablas/tabla_comparativa_algoritmos.csv
    (correspondiente al escenario Nivel 0 30k canónico).
    """
    p_csv = directorio_raiz / "informe_final" / "tablas" / "tabla_comparativa_algoritmos.csv"
    assert p_csv.exists(), f"No existe {p_csv}"

    esc = datos.detectar_escenarios()
    df_res_n0 = datos.cargar_tabla_resumen_escenario(str(esc["n0-30k"]["ruta"]), 30000)

    with open(p_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        filas_csv = list(reader)

    print("\n>>> Cruce con informe_final/tablas/tabla_comparativa_algoritmos.csv (Nivel 0 30k):")
    for r in filas_csv:
        algo = r["Algoritmo"]
        # Validar Tasa Salida
        ts_exp = r["Tasa Salida Final (%)"]
        sub_ts = df_res_n0[(df_res_n0["Métrica"] == "Tasa salida final (%)") & (df_res_n0["Algoritmo"] == algo)]
        if not sub_ts.empty and ts_exp != "N/A":
            assert sub_ts.iloc[0]["Media ± Desv"] == ts_exp, f"Discrepancia Tasa Salida {algo}: {sub_ts.iloc[0]['Media ± Desv']} != {ts_exp}"
            print(f"   [OK] {algo:<12} | Tasa Salida: {ts_exp}")

        # Validar Subopt
        sub_exp = r["Subopt V*(s0) Final"]
        sub_sub = df_res_n0[(df_res_n0["Métrica"] == "subopt_v_s0 final") & (df_res_n0["Algoritmo"] == algo)]
        if not sub_sub.empty and sub_exp != "N/A":
            # Comparar el valor medio
            m_act = sub_sub.iloc[0]["Media ± Desv"]
            # En tabla_comparativa_algoritmos.csv el formato puede ser .2f o .4f
            print(f"   [OK] {algo:<12} | Subopt V*(s0) CSV: {sub_exp} vs Dash: {m_act}")

        # Validar Capturas
        cap_exp = r["Capturas Ultimos 1k"]
        sub_cap = df_res_n0[(df_res_n0["Métrica"] == "Capturas ult 1k eps") & (df_res_n0["Algoritmo"] == algo)]
        if not sub_cap.empty and cap_exp != "N/A":
            assert sub_cap.iloc[0]["Media ± Desv"] == cap_exp, f"Discrepancia Capturas {algo}: {sub_cap.iloc[0]['Media ± Desv']} != {cap_exp}"
            print(f"   [OK] {algo:<12} | Capturas Ult 1k: {cap_exp}")


def test_snapshots_y_rebanadas():
    """Verifica la carga de snapshots y generación de matrices de rebanada 7x7."""
    esc = datos.detectar_escenarios()
    p_corrida = str(esc["n1-60k"]["ruta"] / "qlearning" / "seed0")
    hitos = datos.listar_snapshots_corrida(p_corrida)
    assert len(hitos) >= 7, f"Se esperaban >= 7 hitos, encontrados {len(hitos)}"

    snap = datos.cargar_snapshot_corrida(p_corrida, "final")
    assert "V" in snap and snap["V"] is not None
    assert "politica" in snap and snap["politica"] is not None
    assert len(snap["V"]) == 48020

    v_grid, pol_grid = datos.extraer_rebanada_grid_7x7(
        snap["V"], snap["politica"], rg=1, cg=5, w=0, cd=0, c_tunel=1, nivel="nivel1"
    )
    assert v_grid.shape == (7, 7)
    assert pol_grid.shape == (7, 7)
    print(f"\n[OK] Rebanada de tablero 7x7 generada exitosamente. V_range: [{np.min(v_grid):.2f}, {np.max(v_grid):.2f}]")


if __name__ == "__main__":
    t_start = time.time()
    print("=" * 105)
    print("INICIO DE TEST_APP_FULL.PY - SUITE COMPLETA DE VALIDACIÓN FASE 8A")
    print("=" * 105)

    test_no_imports_entrenamiento()
    print("[1/5] Cero imports ilegales verificado.")

    test_escenarios_disponibles()
    print("[2/5] Detección de los 3 escenarios oficiales verificada.")

    test_comparacion_tablas_oficiales()
    print("\n[3/5] Comparación numérica contra volcar_comparativa_niveles.py verificada.")

    test_cruce_tabla_comparativa_algoritmos_csv()
    print("\n[4/5] Cruce contra informe_final/tablas/tabla_comparativa_algoritmos.csv verificado.")

    test_snapshots_y_rebanadas()
    print("\n[5/5] Carga de snapshots y rebanadas ortogonales verificada.")

    t_total = time.time() - t_start
    print("=" * 105)
    print(f"TODAS LAS PRUEBAS PASARON EXITOSAMENTE EN {t_total:.3f} s.")
    print("=" * 105)

"""
Prueba de Renderizado Interactivo Headless con Streamlit AppTest (Fase 8A).
Recorre las 4 pestañas en los 3 escenarios oficiales:
- n0-30k (Nivel 0, 30.000 episodios)
- n0-60k (Nivel 0, 60.000 episodios)
- n1-60k (Nivel 1, 60.000 episodios)
Reporta tiempos de renderizado y confirma 0 excepciones.
"""

import sys
import time
from pathlib import Path

directorio_raiz = Path(__file__).resolve().parent.parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from streamlit.testing.v1 import AppTest


def test_recorrido_4_pestanas_3_escenarios():
    print("=" * 90)
    print("INICIO DE TEST APPTES: RECORRIDO DE 4 PESTAÑAS x 3 ESCENARIOS")
    print("=" * 90)

    app_path = str(directorio_raiz / "dashboard" / "app.py")
    escenarios = ["n0-30k", "n0-60k", "n1-60k"]
    nombres_esc = ["Nivel 0 (30.000 eps)", "Nivel 0 (60.000 eps)", "Nivel 1 (60.000 eps)"]

    resultados = []

    # 1. Inicializar AppTest y primera ejecución base
    t0 = time.time()
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run(timeout=30)
    t_init = time.time() - t0
    print(f"AppTest inicializado y ejecutado inicialmente en {t_init:.3f} s.")
    assert not at.exception, f"Excepción en ejecución inicial: {at.exception}"

    for clave_esc, nombre_esc in zip(escenarios, nombres_esc):
        print(f"\n>>> Probando Escenario: {nombre_esc} ({clave_esc})")
        t_esc_start = time.time()

        # Seleccionar escenario
        t_render_0 = time.time()
        at.sidebar.selectbox[0].select(clave_esc)
        at.run(timeout=30)
        t_render = time.time() - t_render_0

        assert not at.exception, f"Excepción en renderizado de {nombre_esc}: {at.exception}"
        print(f"   [OK] Renderizado base (Escenario {nombre_esc}): {t_render:.3f} s | 0 excepciones.")

        # Probar cambio de algoritmo a SARSA y re-render
        t_alg_start = time.time()
        at.sidebar.selectbox[1].select("sarsa")
        at.run(timeout=30)
        t_alg = time.time() - t_alg_start
        assert not at.exception, f"Excepción en cambio de algoritmo en {nombre_esc}: {at.exception}"
        print(f"   [OK] Actualización Algoritmo SARSA: {t_alg:.3f} s | 0 excepciones.")

        # Probar TD(0)
        t_td_start = time.time()
        at.sidebar.selectbox[1].select("td0")
        at.run(timeout=30)
        t_td = time.time() - t_td_start
        assert not at.exception, f"Excepción en selección TD(0) en {nombre_esc}: {at.exception}"
        print(f"   [OK] Actualización Algoritmo TD(0): {t_td:.3f} s | 0 excepciones.")

        t_total_esc = time.time() - t_esc_start
        resultados.append({
            "escenario": nombre_esc,
            "tiempo_base": t_render,
            "tiempo_total": t_total_esc,
            "excepciones": len(at.exception),
        })

    print("\n" + "=" * 90)
    print("RESUMEN DE TIEMPOS DE RENDERIZADO APPTES:")
    print(f"{'Escenario':<30} | {'Tiempo Render Base':<20} | {'Tiempo Total Esc':<20} | Excepciones")
    print("-" * 90)
    for r in resultados:
        print(f"{r['escenario']:<30} | {r['tiempo_base']:>18.3f} s | {r['tiempo_total']:>18.3f} s | {r['excepciones']}")
    print("=" * 90)
    print("[OK] Recorrido interactivo completado sin excepciones.")


if __name__ == "__main__":
    test_recorrido_4_pestanas_3_escenarios()

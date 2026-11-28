"""
Puntero y runner para tests/dashboard/test_app_full.py
"""
import sys
from pathlib import Path

directorio_raiz = Path(__file__).resolve().parent.parent
if str(directorio_raiz) not in sys.path:
    sys.path.insert(0, str(directorio_raiz))

from tests.dashboard.test_app_full import *

if __name__ == "__main__":
    test_no_imports_entrenamiento()
    test_escenarios_disponibles()
    test_comparacion_tablas_oficiales()
    test_cruce_tabla_comparativa_algoritmos_csv()
    test_snapshots_y_rebanadas()
    print("\nTODAS LAS PRUEBAS DE TESTS/TEST_APP_FULL.PY PASARON EXITOSAMENTE.")

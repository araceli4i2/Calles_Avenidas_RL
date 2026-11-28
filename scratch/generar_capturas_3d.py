"""
Script para generar las capturas de pantalla 3D en navegador real (Microsoft Edge headless).
Capturas:
1. captura_paso0.png: Paso 0 (inicio de la partida, coordenadas iniciales ratón [0,0] y gato [1,5]).
2. captura_giro.png: Paso 2 de n0 qlearning seed0 (rotación de paredes, cooldown activo, cambio a Mapa B).
3. captura_tunel.png: Paso 1 de n1 qlearning seed0 (túnel atravesado [0,0]->[1,0], anillo de energía y badge).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

DIRECTORIO_RAIZ = Path(__file__).resolve().parent.parent
if str(DIRECTORIO_RAIZ) not in sys.path:
    sys.path.insert(0, str(DIRECTORIO_RAIZ))

import dashboard.datos as datos
import dashboard.visor3d as visor3d
DIR_FIGURAS = DIRECTORIO_RAIZ / "informe_final" / "figuras"
DIR_SCRATCH = DIRECTORIO_RAIZ / "scratch"
DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
DIR_SCRATCH.mkdir(parents=True, exist_ok=True)

EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
assert Path(EDGE_PATH).exists(), f"No se encontró Edge en {EDGE_PATH}"

paredes_dict = datos.cargar_paredes_reglas()
muros_A = paredes_dict[0]
muros_B = paredes_dict[1]
params_tab = datos.cargar_parametros_tablero()

capturas_configs = [
    {
        "nombre": "captura_paso0.png",
        "corrida": DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0",
        "episodio": "final",
        "perfil": "nivel0",
        "paso": 0,
        "descripcion": "Paso 0 inicial (s0): ratón en [0,0], gato en [1,5], Mapa A, cooldown 0",
        "algoritmo": "qlearning",
        "semilla": 0,
        "es_nivel1": False,
    },
    {
        "nombre": "captura_giro.png",
        "corrida": DIRECTORIO_RAIZ / "resultados" / "nivel0" / "qlearning" / "seed0",
        "episodio": "final",
        "perfil": "nivel0",
        "paso": 2,
        "descripcion": "Paso 2 con Giro: ratón en [0,1], paredes deslizándose a Mapa B, cooldown 4",
        "algoritmo": "qlearning",
        "semilla": 0,
        "es_nivel1": False,
    },
    {
        "nombre": "captura_tunel.png",
        "corrida": DIRECTORIO_RAIZ / "resultados" / "nivel1" / "qlearning" / "seed0",
        "episodio": "final",
        "perfil": "nivel1",
        "paso": 1,
        "descripcion": "Paso 1 con Túnel: ratón atraviesa pared hacia [1,0], efecto túnel y badge activo",
        "algoritmo": "qlearning",
        "semilla": 0,
        "es_nivel1": True,
    },
]

print("=" * 80)
print("GENERACIÓN DE CAPTURAS 3D EN NAVEGADOR REAL (HEADLESS EDGE)")
print("=" * 80)

for cfg in capturas_configs:
    rep = visor3d.cargar_replay(cfg["corrida"], cfg["episodio"], perfil=cfg["perfil"])
    params = {
        "tamano_tablero": params_tab["tamano"],
        "salida": params_tab["salida"],
        "inicio_raton": params_tab["inicio_raton"],
        "inicio_gato": params_tab["inicio_gato"],
        "es_nivel1": cfg["es_nivel1"],
        "algoritmo": cfg["algoritmo"],
        "semilla": cfg["semilla"],
        "episodio": cfg["episodio"],
        "escenario_nombre": cfg["perfil"],
        "paso_inicial": cfg["paso"],
    }
    html = visor3d.generar_html_visor3d(rep, muros_A, muros_B, params, visor_id="visor_cap")

    # Guardar archivo HTML temporal
    html_file = DIR_SCRATCH / f"temp_{cfg['nombre'].replace('.png', '.html')}"
    html_file.write_text(html, encoding="utf-8")

    out_fig = DIR_FIGURAS / cfg["nombre"]
    out_scratch = DIR_SCRATCH / cfg["nombre"]

    # Ejecutar Edge en modo headless para renderizar WebGL y tomar screenshot
    cmd = [
        EDGE_PATH,
        "--headless=new",
        "--use-angle=d3d11",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        f"--screenshot={str(out_fig)}",
        "--window-size=1280,720",
        html_file.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)

    # Copiar también a scratch
    if out_fig.exists():
        import shutil
        shutil.copy(out_fig, out_scratch)
        sz = out_fig.stat().st_size
        print(f"[OK] {cfg['nombre']}: {sz} bytes guardados en informe_final/figuras/ y scratch/.")
        print(f"     Descripción: {cfg['descripcion']}")
    else:
        print(f"[ERROR] No se generó {out_fig}. Stderr: {res.stderr}")

print("=" * 80)
print("CAPTURAS COMPLETADAS SATISFACTORIAMENTE.")

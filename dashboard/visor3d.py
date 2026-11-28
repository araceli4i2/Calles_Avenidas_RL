"""
Módulo de visualización 3D interactiva para Calles y Avenidas (Fase 8B).
Genera componentes Three.js autónomos con OrbitControls para reproducir replays.

Características:
- Carga offline de vendor/three.min.js (r128) y vendor/OrbitControls.js.
- Escena 3D: Tablero NxN, paredes A y B como cajas finas, ratón (esfera), gato (cono), queso (salida).
- Animación fluida de deslizamiento de paredes entre Mapa A y B (0.5 s).
- Animación de habilidad de túnel con efecto de cambio de fase y anillo de energía.
- HUD completo: Paso, Mapa, Cooldown, Recompensa acumulada y Cargas de túnel.
- Controles interactivos: Play/Pausa, Paso a paso, Slider de progreso, Selector de velocidad, Vistas 3D/2D.
- Rótulo reglamentario: 'Ilustración de una partida, no evidencia estadística'.
- Generación automática de replays faltantes con asegurar_replay.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Rutas base
DIR_DASHBOARD = Path(__file__).resolve().parent
DIR_VENDOR = DIR_DASHBOARD / "vendor"
RUTA_THREE_JS = DIR_VENDOR / "three.min.js"
RUTA_ORBIT_CONTROLS = DIR_VENDOR / "OrbitControls.js"
RUTA_REGLAS_YAML = DIR_DASHBOARD.parent / "reglas.yaml"


def _leer_vendor_cached() -> Tuple[str, str]:
    """Lee y almacena en caché el código JS de Three.js y OrbitControls."""
    if not RUTA_THREE_JS.exists():
        raise FileNotFoundError(f"No se encontró {RUTA_THREE_JS}. Requiere three.min.js r128 en vendor/.")
    if not RUTA_ORBIT_CONTROLS.exists():
        raise FileNotFoundError(f"No se encontró {RUTA_ORBIT_CONTROLS}. Requiere OrbitControls.js en vendor/.")

    three_js = RUTA_THREE_JS.read_text(encoding="utf-8")
    orbit_controls = RUTA_ORBIT_CONTROLS.read_text(encoding="utf-8")
    return three_js, orbit_controls


def asegurar_replay(
    carpeta_corrida: Union[str, Path],
    episodio: Union[int, str],
    perfil: Optional[str] = None,
    semilla_env: int = 42,
) -> Path:
    """Verifica o genera el archivo replay delegando en dashboard.jugar."""
    from dashboard.jugar import asegurar_replay as _asegurar_replay
    return _asegurar_replay(carpeta_corrida, episodio, perfil=perfil, semilla_env=semilla_env)


def listar_replays_corrida(carpeta_corrida: Union[str, Path]) -> List[str]:
    """Lista los episodios disponibles para replay en la corrida dada."""
    p = Path(carpeta_corrida)
    episodios = set()
    p_rep = p / "replays"
    if p_rep.exists():
        for f in p_rep.glob("replay_ep*.json"):
            nombre = f.stem.replace("replay_ep", "")
            episodios.add(nombre)

    p_snap = p / "snapshots"
    if p_snap.exists():
        for f in p_snap.glob("snapshot_ep*.npz"):
            nombre = f.stem.replace("snapshot_ep", "")
            episodios.add(nombre)

    if not episodios:
        return ["1", "100", "final"]

    def orden_ep(e: str) -> Tuple[int, int]:
        if e.isdigit():
            return (0, int(e))
        if e.lower() == "final":
            return (1, 99999999)
        return (2, 0)

    return sorted(list(episodios), key=orden_ep)


def cargar_replay(
    carpeta_corrida: Union[str, Path],
    episodio: Union[int, str],
    perfil: Optional[str] = None,
) -> Dict[str, Any]:
    """Carga el archivo replay JSON, generándolo automáticamente si faltase."""
    ruta = asegurar_replay(carpeta_corrida, episodio, perfil=perfil)
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def generar_html_visor3d(
    replay: Dict[str, Any],
    muros_A: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    muros_B: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    parametros: Dict[str, Any],
    visor_id: str = "visor3d_canvas",
    altura_px: int = 680,
) -> str:
    """
    Construye la página HTML autocontenida que renderiza la escena Three.js con OrbitControls,
    animaciones de paredes deslizantes, animaciones de túnel, HUD y controles de reproducción.
    """
    three_js, orbit_controls = _leer_vendor_cached()

    # Serializar datos necesarios a JSON para incrustar limpiamente
    muros_a_serializable = [[[w[0][0], w[0][1]], [w[1][0], w[1][1]]] for w in muros_A]
    muros_b_serializable = [[[w[0][0], w[0][1]], [w[1][0], w[1][1]]] for w in muros_B]

    datos_escena = {
        "visor_id": visor_id,
        "tamano": int(parametros.get("tamano_tablero", 7)),
        "salida": list(parametros.get("salida", [6, 6])),
        "inicio_raton": list(parametros.get("inicio_raton", [0, 0])),
        "inicio_gato": list(parametros.get("inicio_gato", [1, 5])),
        "es_nivel1": bool(parametros.get("es_nivel1", False)),
        "algoritmo": str(parametros.get("algoritmo", "Algoritmo")),
        "semilla": int(parametros.get("semilla", 0)),
        "episodio": str(parametros.get("episodio", "final")),
        "escenario_nombre": str(parametros.get("escenario_nombre", "Escenario")),
        "paso_inicial": int(parametros.get("paso_inicial", 0)),
        "muros_A": muros_a_serializable,
        "muros_B": muros_b_serializable,
        "replay": replay,
    }

    json_datos_escena = json.dumps(datos_escena, ensure_ascii=False)

    html_template = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Visor 3D - Calles y Avenidas</title>
  <style>
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      user-select: none;
    }
    body, html {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background-color: #0b0f19;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f1f5f9;
    }
    #visor-container {
      position: relative;
      width: 100%;
      height: 100%;
      display: flex;
      flex-direction: column;
      background: radial-gradient(circle at center, #131b2e 0%, #080c14 100%);
    }
    #canvas-container {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      z-index: 1;
    }
    canvas {
      display: block;
      width: 100% !important;
      height: 100% !important;
    }

    /* Rótulo obligatorio */
    .banner-aviso {
      position: absolute;
      top: 10px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 20;
      background: rgba(15, 23, 42, 0.88);
      border: 1px solid rgba(245, 158, 11, 0.5);
      color: #fbbf24;
      font-size: 11px;
      font-weight: 600;
      padding: 4px 14px;
      border-radius: 9999px;
      box-shadow: 0 4px 12px rgba(0,0,0,0.4);
      letter-spacing: 0.3px;
      pointer-events: none;
      backdrop-filter: blur(4px);
    }

    /* HUD Superior */
    .hud-panel {
      position: absolute;
      top: 42px;
      left: 14px;
      z-index: 10;
      background: rgba(15, 23, 42, 0.82);
      border: 1px solid rgba(148, 163, 184, 0.2);
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 12px;
      line-height: 1.5;
      backdrop-filter: blur(8px);
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
      min-width: 190px;
      pointer-events: auto;
    }
    .hud-title {
      font-size: 13px;
      font-weight: 700;
      color: #38bdf8;
      margin-bottom: 6px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.15);
      padding-bottom: 4px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .hud-row {
      display: flex;
      justify-content: space-between;
      margin-bottom: 3px;
    }
    .hud-label {
      color: #94a3b8;
      font-size: 11px;
    }
    .hud-val {
      font-weight: 600;
      color: #f8fafc;
      font-family: monospace;
      font-size: 12px;
    }

    /* Badges */
    .badge-mapa {
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-size: 11px;
    }
    .badge-mapa-a {
      background: rgba(56, 189, 248, 0.25);
      color: #38bdf8;
      border: 1px solid #38bdf8;
    }
    .badge-mapa-b {
      background: rgba(249, 115, 22, 0.25);
      color: #fb923c;
      border: 1px solid #f97316;
    }

    .badge-tunel-activo {
      display: inline-block;
      margin-top: 4px;
      background: rgba(6, 182, 212, 0.3);
      color: #22d3ee;
      border: 1px solid #06b6d4;
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 10px;
      font-weight: 700;
      text-align: center;
      animation: pulse 1s infinite alternate;
    }

    .badge-alerta-ep {
      display: block;
      margin-top: 6px;
      background: rgba(245, 158, 11, 0.25);
      border: 1px solid rgba(245, 158, 11, 0.7);
      color: #fde047;
      border-radius: 4px;
      padding: 3px 8px;
      font-size: 10px;
      font-weight: 700;
      text-align: center;
    }
    @keyframes pulse {
      0% { opacity: 0.7; transform: scale(0.98); }
      100% { opacity: 1; transform: scale(1.02); }
    }

    /* Botones de Vista (Superior Derecha) */
    .view-controls {
      position: absolute;
      top: 42px;
      right: 14px;
      z-index: 10;
      display: flex;
      gap: 6px;
    }
    .btn-view {
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.3);
      color: #cbd5e1;
      padding: 6px 10px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      backdrop-filter: blur(4px);
      transition: all 0.2s ease;
    }
    .btn-view:hover {
      background: rgba(30, 41, 59, 0.95);
      border-color: #38bdf8;
      color: #ffffff;
    }
    .btn-view.active {
      background: #0284c7;
      border-color: #38bdf8;
      color: #ffffff;
    }

    /* Barra de Controles Inferior */
    .controls-panel {
      position: absolute;
      bottom: 12px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 10;
      width: calc(100% - 28px);
      max-width: 680px;
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid rgba(148, 163, 184, 0.25);
      border-radius: 12px;
      padding: 10px 16px;
      backdrop-filter: blur(10px);
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .step-slider {
      flex: 1;
      height: 6px;
      -webkit-appearance: none;
      appearance: none;
      background: #334155;
      border-radius: 3px;
      outline: none;
      cursor: pointer;
    }
    .step-slider::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #38bdf8;
      cursor: pointer;
      box-shadow: 0 0 8px #38bdf8;
      transition: transform 0.1s ease;
    }
    .step-slider::-webkit-slider-thumb:hover {
      transform: scale(1.2);
    }
    .step-counter {
      font-family: monospace;
      font-size: 12px;
      font-weight: 600;
      color: #94a3b8;
      min-width: 60px;
      text-align: right;
    }

    .buttons-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .btn-group {
      display: flex;
      gap: 6px;
      align-items: center;
    }
    .btn-ctrl {
      background: #1e293b;
      border: 1px solid #475569;
      color: #f1f5f9;
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .btn-ctrl:hover {
      background: #334155;
      border-color: #94a3b8;
    }
    .btn-ctrl.btn-primary {
      background: #0284c7;
      border-color: #38bdf8;
      color: #ffffff;
      min-width: 75px;
    }
    .btn-ctrl.btn-primary:hover {
      background: #0369a1;
    }
    .speed-select {
      display: flex;
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 6px;
      overflow: hidden;
    }
    .btn-speed {
      background: transparent;
      border: none;
      color: #94a3b8;
      padding: 5px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-speed:hover {
      color: #f8fafc;
      background: #1e293b;
    }
    .btn-speed.active {
      background: #38bdf8;
      color: #0f172a;
      font-weight: 700;
    }

    .badge-resultado {
      font-size: 11px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 4px;
    }
    .res-salida {
      background: rgba(34, 197, 94, 0.25);
      color: #4ade80;
      border: 1px solid #22c55e;
    }
    .res-captura {
      background: rgba(239, 68, 68, 0.25);
      color: #f87171;
      border: 1px solid #ef4444;
    }
    .res-curso {
      background: rgba(148, 163, 184, 0.2);
      color: #cbd5e1;
      border: 1px solid #64748b;
    }
  </style>
  <script>
___THREE_JS___
  </script>
  <script>
___ORBIT_CONTROLS___
  </script>
</head>
<body>
  <div id="visor-container">
    <div class="banner-aviso">⚠️ Ilustración de una partida, no evidencia estadística</div>

    <!-- HUD Overlay -->
    <div class="hud-panel">
      <div class="hud-title">
        <span id="hud-escenario-txt">Partida 3D</span>
        <span id="hud-res-badge" class="badge-resultado res-curso">En curso</span>
      </div>
      <div class="hud-row">
        <span class="hud-label">Paso:</span>
        <span class="hud-val" id="hud-paso-txt">0 / 0</span>
      </div>
      <div class="hud-row">
        <span class="hud-label">Mapa activo:</span>
        <span id="hud-mapa-txt" class="badge-mapa badge-mapa-a">Mapa A</span>
      </div>
      <div class="hud-row">
        <span class="hud-label">Cooldown giro:</span>
        <span class="hud-val" id="hud-cooldown-txt">0</span>
      </div>
      <div class="hud-row">
        <span class="hud-label">Recompensa acum.:</span>
        <span class="hud-val" id="hud-recompensa-txt">0.0</span>
      </div>
      <div class="hud-row" id="hud-cargas-row">
        <span class="hud-label">Cargas túnel:</span>
        <span class="hud-val" id="hud-cargas-txt">1 / 1</span>
      </div>
      <div class="hud-row">
        <span class="hud-label">Última acción:</span>
        <span class="hud-val" id="hud-accion-txt" style="color: #38bdf8;">Inicio</span>
      </div>
      <div id="hud-tunel-badge" class="badge-tunel-activo" style="display: none;">⚡ ¡TÚNEL ATRAVESADO!</div>
      <div id="hud-alerta-ep" class="badge-alerta-ep" style="display: none;">⚠️ Política casi sin entrenar</div>
    </div>

    <!-- Controles de Cámara -->
    <div class="view-controls">
      <button id="btn-cam-orbital" class="btn-view active" title="Cámara 3D Orbital libre">🎥 Orbital 3D</button>
      <button id="btn-cam-cenital" class="btn-view" title="Vista cenital 2D vertical">📐 Cenital 2D</button>
      <button id="btn-cam-reset" class="btn-view" title="Centrar cámara">🔄 Centrar</button>
    </div>

    <!-- Canvas 3D -->
    <div id="canvas-container"></div>

    <!-- Controles de Reproducción -->
    <div class="controls-panel">
      <div class="slider-row">
        <input type="range" id="progress-slider" class="step-slider" min="0" max="1" value="0" step="1">
        <span id="step-counter-txt" class="step-counter">0 / 0</span>
      </div>
      <div class="buttons-row">
        <div class="btn-group">
          <button id="btn-restart" class="btn-ctrl" title="Ir al paso inicial">⏮</button>
          <button id="btn-prev" class="btn-ctrl" title="Paso anterior">◀</button>
          <button id="btn-play" class="btn-ctrl btn-primary" title="Reproducir / Pausar">▶ Play</button>
          <button id="btn-next" class="btn-ctrl" title="Paso siguiente">▶</button>
          <button id="btn-end" class="btn-ctrl" title="Ir al paso final">⏭</button>
        </div>

        <div class="speed-select">
          <button class="btn-speed" data-speed="0.5">0.5x</button>
          <button class="btn-speed active" data-speed="1.0">1.0x</button>
          <button class="btn-speed" data-speed="2.0">2.0x</button>
          <button class="btn-speed" data-speed="4.0">4.0x</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    (function() {
      // 1. Cargar Datos Inyectados
      const ENV_DATA = ___ENV_DATA___;
      const N = ENV_DATA.tamano || 7;
      const replay = ENV_DATA.replay || {};
      const tray = replay.trayectoria || [];
      const totalSteps = tray.length;

      // 2. Construir Keyframes Completos [0..totalSteps]
      // Keyframe 0 es el estado previo a ejecutar el paso 1
      const keyframes = [];
      if (totalSteps > 0) {
        const p0 = tray[0];
        let cargasInicial = ENV_DATA.es_nivel1 ? 1 : null;
        if (p0.cargas_tunel !== undefined && p0.cargas_tunel !== null) {
          cargasInicial = p0.cargas_tunel;
        }
        keyframes.push({
          paso: 0,
          raton: [p0.raton[0], p0.raton[1]],
          gato: [p0.gato[0], p0.gato[1]],
          mapa: p0.mapa,
          cooldown: p0.cooldown,
          recompensa_acum: 0.0,
          cargas_tunel: cargasInicial,
          accion_nombre: "Inicio",
          es_tunel: false,
          choque: false,
          fin: "en_curso"
        });

        let rAcum = 0.0;
        let cActual = cargasInicial;

        for (let i = 0; i < totalSteps; i++) {
          const step = tray[i];
          rAcum += Number(step.recompensa || 0);

          // Detectar túnel
          const act = step.accion;
          const actNom = String(step.accion_nombre || "").toLowerCase();
          const esTunel = (act >= 5 && act <= 8) || actNom.includes("tunel") || actNom.includes("túnel");

          if (step.cargas_tunel !== undefined && step.cargas_tunel !== null) {
            cActual = step.cargas_tunel;
          } else if (esTunel && !step.choque && cActual > 0) {
            cActual -= 1;
          }

          let finEstado = "en_curso";
          if (i === totalSteps - 1) {
            finEstado = replay.resultado || "finalizado";
          }

          let nextCd = 0;
          if (i + 1 < totalSteps) {
            nextCd = tray[i + 1].cooldown;
          } else {
            nextCd = (act === 4 && !step.choque) ? 4 : Math.max(0, step.cooldown - 1);
          }

          keyframes.push({
            paso: i + 1,
            raton: [step.raton_sig[0], step.raton_sig[1]],
            gato: [step.gato_sig[0], step.gato_sig[1]],
            mapa: step.mapa_sig !== undefined ? step.mapa_sig : step.mapa,
            cooldown: nextCd,
            recompensa_acum: rAcum,
            cargas_tunel: cActual,
            accion_nombre: step.accion_nombre || ("Acción " + act),
            es_tunel: esTunel,
            choque: Boolean(step.choque),
            fin: finEstado
          });
        }
      } else {
        keyframes.push({
          paso: 0,
          raton: [ENV_DATA.inicio_raton[0], ENV_DATA.inicio_raton[1]],
          gato: [ENV_DATA.inicio_gato[0], ENV_DATA.inicio_gato[1]],
          mapa: 0,
          cooldown: 0,
          recompensa_acum: 0.0,
          cargas_tunel: ENV_DATA.es_nivel1 ? 1 : null,
          accion_nombre: "Inicio",
          es_tunel: false,
          choque: false,
          fin: "en_curso"
        });
      }

      // Configuración de UI
      const slider = document.getElementById("progress-slider");
      const stepCounter = document.getElementById("step-counter-txt");
      const hudPaso = document.getElementById("hud-paso-txt");
      const hudMapa = document.getElementById("hud-mapa-txt");
      const hudCooldown = document.getElementById("hud-cooldown-txt");
      const hudRecompensa = document.getElementById("hud-recompensa-txt");
      const hudCargasRow = document.getElementById("hud-cargas-row");
      const hudCargas = document.getElementById("hud-cargas-txt");
      const hudAccion = document.getElementById("hud-accion-txt");
      const hudResBadge = document.getElementById("hud-res-badge");
      const hudTunelBadge = document.getElementById("hud-tunel-badge");
      const hudEscenario = document.getElementById("hud-escenario-txt");
      const btnPlay = document.getElementById("btn-play");

      slider.max = totalSteps;
      slider.value = 0;
      hudEscenario.textContent = `${ENV_DATA.algoritmo.toUpperCase()} (s${ENV_DATA.semilla}) ep${ENV_DATA.episodio}`;

      // Rotulación reglamentaria para episodios tempranos
      const epStr = String(ENV_DATA.episodio || "").toLowerCase();
      if (epStr === "1" || epStr === "100") {
        const alertaEp = document.getElementById("hud-alerta-ep");
        if (alertaEp) {
          alertaEp.style.display = "block";
          alertaEp.textContent = `⚠️ Ep ${ENV_DATA.episodio}: política casi sin entrenar`;
        }
      }

      if (!ENV_DATA.es_nivel1) {
        hudCargasRow.style.display = "none";
      }

      // Coordenadas mundo
      function gridToWorld(r, c) {
        const x = c - (N - 1) / 2.0;
        const z = r - (N - 1) / 2.0;
        return { x, z };
      }

      // 3. Inicializar Three.js
      const container = document.getElementById("canvas-container");
      const width = container.clientWidth || window.innerWidth;
      const height = container.clientHeight || window.innerHeight;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0b0f19);

      // Cámara Orbital
      const cameraOrbital = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
      cameraOrbital.position.set(0, 9.8, 8.8);

      // Cámara Cenital (2D)
      const cameraCenital = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
      cameraCenital.position.set(0, 14.5, 0.001);
      cameraCenital.up.set(0, 0, -1); // +Z es abajo (aumenta fila), +X es derecha (aumenta col)

      let activeCamera = cameraOrbital;

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      container.appendChild(renderer.domElement);

      const controls = new THREE.OrbitControls(cameraOrbital, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.maxPolarAngle = Math.PI / 2 - 0.05;
      controls.minDistance = 4;
      controls.maxDistance = 22;

      // Iluminación
      const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
      scene.add(ambientLight);

      const dirLight = new THREE.DirectionalLight(0xffffff, 0.85);
      dirLight.position.set(10, 18, 12);
      dirLight.castShadow = true;
      dirLight.shadow.mapSize.width = 1024;
      dirLight.shadow.mapSize.height = 1024;
      dirLight.shadow.camera.near = 0.5;
      dirLight.shadow.camera.far = 40;
      const d = 8;
      dirLight.shadow.camera.left = -d;
      dirLight.shadow.camera.right = d;
      dirLight.shadow.camera.top = d;
      dirLight.shadow.camera.bottom = -d;
      scene.add(dirLight);

      const pointLight = new THREE.PointLight(0x38bdf8, 0.5, 20);
      pointLight.position.set(-6, 8, -6);
      scene.add(pointLight);

      // 4. Tablero y Baldosas
      const floorGroup = new THREE.Group();
      const tileGeo = new THREE.BoxGeometry(0.96, 0.1, 0.96);
      const matTileDark = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.8 });
      const matTileLight = new THREE.MeshStandardMaterial({ color: 0x27354a, roughness: 0.8 });

      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          const pos = gridToWorld(r, c);
          const mat = (r + c) % 2 === 0 ? matTileLight : matTileDark;
          const tile = new THREE.Mesh(tileGeo, mat);
          tile.position.set(pos.x, -0.05, pos.z);
          tile.receiveShadow = true;
          floorGroup.add(tile);
        }
      }
      scene.add(floorGroup);

      // Marco perimetral
      const frameMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.5, roughness: 0.5 });
      const frameThick = 0.12;
      const frameHeight = 0.55;
      const boardWidth = N;

      function createWallBox(w, h, d, x, y, z, mat, parent) {
        const geo = new THREE.BoxGeometry(w, h, d);
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(x, y, z);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        parent.add(mesh);
        return mesh;
      }

      // Muros exteriores fijos
      const borderGroup = new THREE.Group();
      const halfN = (N - 1) / 2.0;
      createWallBox(boardWidth + frameThick * 2, frameHeight, frameThick, 0, frameHeight / 2, -halfN - 0.5 - frameThick / 2, frameMat, borderGroup);
      createWallBox(boardWidth + frameThick * 2, frameHeight, frameThick, 0, frameHeight / 2, halfN + 0.5 + frameThick / 2, frameMat, borderGroup);
      createWallBox(frameThick, frameHeight, boardWidth, -halfN - 0.5 - frameThick / 2, frameHeight / 2, 0, frameMat, borderGroup);
      createWallBox(frameThick, frameHeight, boardWidth, halfN + 0.5 + frameThick / 2, frameHeight / 2, 0, frameMat, borderGroup);
      scene.add(borderGroup);

      // 5. Muros Interiores (Mapas A y B)
      const wallHeight = 0.52;
      const wallThick = 0.08;

      const groupWallsA = new THREE.Group();
      const groupWallsB = new THREE.Group();

      const matWallA = new THREE.MeshStandardMaterial({
        color: 0x0284c7,
        roughness: 0.4,
        metalness: 0.2,
        emissive: 0x0369a1,
        emissiveIntensity: 0.15
      });
      const matWallB = new THREE.MeshStandardMaterial({
        color: 0xea580c,
        roughness: 0.4,
        metalness: 0.2,
        emissive: 0xc2410c,
        emissiveIntensity: 0.15
      });

      function buildWalls(wallsList, mat, group) {
        for (let i = 0; i < wallsList.length; i++) {
          const w = wallsList[i];
          const p1 = w[0];
          const p2 = w[1];
          const r1 = p1[0], c1 = p1[1];
          const r2 = p2[0], c2 = p2[1];

          if (r1 === r2) {
            // Muro vertical entre celdas en Z
            const x = ((c1 + c2) / 2.0) - (N - 1) / 2.0;
            const z = r1 - (N - 1) / 2.0;
            createWallBox(wallThick, wallHeight, 0.94, x, 0, z, mat, group);
          } else {
            // Muro horizontal entre celdas en X
            const x = c1 - (N - 1) / 2.0;
            const z = ((r1 + r2) / 2.0) - (N - 1) / 2.0;
            createWallBox(0.94, wallHeight, wallThick, x, 0, z, mat, group);
          }
        }
      }

      buildWalls(ENV_DATA.muros_A, matWallA, groupWallsA);
      buildWalls(ENV_DATA.muros_B, matWallB, groupWallsB);

      // Inicializar posiciones de paredes (Mapa A levantado, B escondido)
      groupWallsA.position.y = wallHeight / 2;
      groupWallsB.position.y = -wallHeight * 0.8;
      scene.add(groupWallsA);
      scene.add(groupWallsB);

      // 6. Queso (Salida)
      const cheeseGroup = new THREE.Group();
      const cheeseGeo = new THREE.CylinderGeometry(0.38, 0.38, 0.24, 24, 1, false, 0, Math.PI * 0.45);
      const cheeseMat = new THREE.MeshStandardMaterial({
        color: 0xfbbf24,
        roughness: 0.3,
        emissive: 0xf59e0b,
        emissiveIntensity: 0.25
      });
      const cheeseMesh = new THREE.Mesh(cheeseGeo, cheeseMat);
      cheeseMesh.rotation.x = Math.PI / 2;
      cheeseMesh.rotation.z = Math.PI * 0.25;
      cheeseMesh.castShadow = true;
      cheeseGroup.add(cheeseMesh);

      const salidaWorld = gridToWorld(ENV_DATA.salida[0], ENV_DATA.salida[1]);
      cheeseGroup.position.set(salidaWorld.x, 0.16, salidaWorld.z);
      scene.add(cheeseGroup);

      // Pad luminoso bajo el queso
      const padGeo = new THREE.RingGeometry(0.1, 0.44, 24);
      const padMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.4 });
      const padMesh = new THREE.Mesh(padGeo, padMat);
      padMesh.rotation.x = -Math.PI / 2;
      padMesh.position.set(salidaWorld.x, 0.01, salidaWorld.z);
      scene.add(padMesh);

      // 7. Personaje Ratón
      const mouseGroup = new THREE.Group();
      const mouseMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.5, metalness: 0.1 });
      const pinkMat = new THREE.MeshStandardMaterial({ color: 0xf472b6, roughness: 0.6 });
      const blackMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });

      // Cuerpo
      const mBody = new THREE.Mesh(new THREE.SphereGeometry(0.22, 24, 24), mouseMat);
      mBody.castShadow = true;
      mouseGroup.add(mBody);

      // Nariz
      const mNose = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 12), pinkMat);
      mNose.position.set(0, 0.02, 0.21);
      mouseGroup.add(mNose);

      // Orejas
      const mEarL = new THREE.Mesh(new THREE.SphereGeometry(0.085, 12, 12), mouseMat);
      mEarL.position.set(-0.13, 0.17, -0.04);
      mouseGroup.add(mEarL);
      const mEarR = new THREE.Mesh(new THREE.SphereGeometry(0.085, 12, 12), mouseMat);
      mEarR.position.set(0.13, 0.17, -0.04);
      mouseGroup.add(mEarR);

      // Ojos
      const mEyeL = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 8), blackMat);
      mEyeL.position.set(-0.08, 0.09, 0.16);
      mouseGroup.add(mEyeL);
      const mEyeR = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 8), blackMat);
      mEyeR.position.set(0.08, 0.09, 0.16);
      mouseGroup.add(mEyeR);

      // Anillo túnel
      const tunnelRingGeo = new THREE.RingGeometry(0.26, 0.42, 32);
      const tunnelRingMat = new THREE.MeshBasicMaterial({
        color: 0x00f0ff,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.0
      });
      const tunnelRing = new THREE.Mesh(tunnelRingGeo, tunnelRingMat);
      tunnelRing.rotation.x = -Math.PI / 2;
      tunnelRing.position.y = 0.02;
      mouseGroup.add(tunnelRing);

      scene.add(mouseGroup);

      // 8. Personaje Gato
      const catGroup = new THREE.Group();
      const catMat = new THREE.MeshStandardMaterial({
        color: 0xdc2626,
        roughness: 0.4,
        emissive: 0x991b1b,
        emissiveIntensity: 0.2
      });
      const catEyeMat = new THREE.MeshBasicMaterial({ color: 0x4ade80 });

      // Cuerpo cónico
      const cBody = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.54, 24), catMat);
      cBody.position.y = 0.27;
      cBody.castShadow = true;
      catGroup.add(cBody);

      // Orejas
      const cEarGeo = new THREE.ConeGeometry(0.08, 0.16, 12);
      const cEarL = new THREE.Mesh(cEarGeo, catMat);
      cEarL.position.set(-0.11, 0.52, 0);
      cEarL.rotation.z = 0.2;
      catGroup.add(cEarL);
      const cEarR = new THREE.Mesh(cEarGeo, catMat);
      cEarR.position.set(0.11, 0.52, 0);
      cEarR.rotation.z = -0.2;
      catGroup.add(cEarR);

      // Ojos brillantes
      const cEyeL = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 12), catEyeMat);
      cEyeL.position.set(-0.09, 0.35, 0.16);
      catGroup.add(cEyeL);
      const cEyeR = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 12), catEyeMat);
      cEyeR.position.set(0.09, 0.35, 0.16);
      catGroup.add(cEyeR);

      scene.add(catGroup);

      // Estado de Animación y Reproducción
      let currentStepFloat = 0.0;
      let isPlaying = false;
      let playSpeed = 1.0;
      let targetMap = 0;

      function updateHUD(kf) {
        hudPaso.textContent = `${kf.paso} / ${totalSteps}`;
        stepCounter.textContent = `${kf.paso} / ${totalSteps}`;
        slider.value = kf.paso;

        if (kf.mapa === 0) {
          hudMapa.className = "badge-mapa badge-mapa-a";
          hudMapa.textContent = "Mapa A";
        } else {
          hudMapa.className = "badge-mapa badge-mapa-b";
          hudMapa.textContent = "Mapa B";
        }

        hudCooldown.textContent = kf.cooldown;
        hudRecompensa.textContent = kf.recompensa_acum.toFixed(1);
        if (kf.recompensa_acum > 0) {
          hudRecompensa.style.color = "#4ade80";
        } else if (kf.recompensa_acum < 0) {
          hudRecompensa.style.color = "#f87171";
        } else {
          hudRecompensa.style.color = "#f8fafc";
        }

        if (ENV_DATA.es_nivel1) {
          hudCargas.textContent = kf.cargas_tunel !== null ? `${kf.cargas_tunel} / 1` : "0 / 1";
        }

        hudAccion.textContent = kf.accion_nombre;
        if (kf.es_tunel) {
          hudTunelBadge.style.display = "inline-block";
        } else {
          hudTunelBadge.style.display = "none";
        }

        if (kf.fin === "salida") {
          hudResBadge.className = "badge-resultado res-salida";
          hudResBadge.textContent = "Victoria (Salida)";
        } else if (kf.fin === "captura") {
          hudResBadge.className = "badge-resultado res-captura";
          hudResBadge.textContent = "Derrota (Captura)";
        } else {
          hudResBadge.className = "badge-resultado res-curso";
          hudResBadge.textContent = "En curso";
        }
      }

      function aplicarEstadoEnFrame(stepFloat) {
        if (keyframes.length === 0) return;

        const idx0 = Math.floor(stepFloat);
        const idx1 = Math.min(keyframes.length - 1, idx0 + 1);
        const frac = stepFloat - idx0;

        const kf0 = keyframes[idx0];
        const kf1 = keyframes[idx1];

        // Posiciones interpoladas mundo
        const w0R = gridToWorld(kf0.raton[0], kf0.raton[1]);
        const w1R = gridToWorld(kf1.raton[0], kf1.raton[1]);
        const rx = w0R.x + (w1R.x - w0R.x) * frac;
        const rz = w0R.z + (w1R.z - w0R.z) * frac;

        const w0G = gridToWorld(kf0.gato[0], kf0.gato[1]);
        const w1G = gridToWorld(kf1.gato[0], kf1.gato[1]);
        const gx = w0G.x + (w1G.x - w0G.x) * frac;
        const gz = w0G.z + (w1G.z - w0G.z) * frac;

        mouseGroup.position.set(rx, 0.22, rz);
        catGroup.position.set(gx, 0.0, gz);

        // Rotación orientada hacia el destino
        if (idx0 !== idx1) {
          const dxR = w1R.x - w0R.x;
          const dzR = w1R.z - w0R.z;
          if (Math.abs(dxR) > 0.01 || Math.abs(dzR) > 0.01) {
            mouseGroup.rotation.y = Math.atan2(dxR, dzR);
          }

          const dxG = w1G.x - w0G.x;
          const dzG = w1G.z - w0G.z;
          if (Math.abs(dxG) > 0.01 || Math.abs(dzG) > 0.01) {
            catGroup.rotation.y = Math.atan2(dxG, dzG);
          }
        }

        // Animación de túnel
        if (kf1.es_tunel && frac > 0.01 && frac < 0.99) {
          tunnelRingMat.opacity = Math.sin(frac * Math.PI) * 0.8;
          mouseMat.transparent = true;
          mouseMat.opacity = 0.45;
          const scalePulse = 1.0 + Math.sin(frac * Math.PI * 4.0) * 0.15;
          tunnelRing.scale.set(scalePulse, scalePulse, scalePulse);
        } else {
          tunnelRingMat.opacity = 0.0;
          mouseMat.transparent = false;
          mouseMat.opacity = 1.0;
        }

        // Animación de paredes: mapa objetivo
        targetMap = frac < 0.5 ? kf0.mapa : kf1.mapa;

        // Actualizar HUD con el keyframe entero más cercano
        const nearestKf = frac >= 0.5 ? kf1 : kf0;
        updateHUD(nearestKf);
      }

      // 9. Bucle de Render y Animación
      let lastTime = performance.now();

      function animate(time) {
        requestAnimationFrame(animate);
        const dt = Math.min((time - lastTime) / 1000.0, 0.1);
        lastTime = time;

        if (isPlaying && totalSteps > 0) {
          // 1 paso por segundo a velocidad 1.0x
          currentStepFloat += dt * playSpeed * 1.2;
          if (currentStepFloat >= totalSteps) {
            currentStepFloat = totalSteps;
            isPlaying = false;
            btnPlay.textContent = "▶ Play";
            btnPlay.classList.remove("active");
          }
          aplicarEstadoEnFrame(currentStepFloat);
        }

        // Deslizamiento suave de paredes (0.5 s)
        const targetYA = targetMap === 0 ? wallHeight / 2 : -wallHeight * 0.8;
        const targetYB = targetMap === 1 ? wallHeight / 2 : -wallHeight * 0.8;
        const lerpSpeed = dt * (1.0 / 0.5) * 3.5;

        groupWallsA.position.y += (targetYA - groupWallsA.position.y) * Math.min(1.0, lerpSpeed);
        groupWallsB.position.y += (targetYB - groupWallsB.position.y) * Math.min(1.0, lerpSpeed);

        // Flotación y rotación sutil del queso
        cheeseGroup.position.y = 0.16 + Math.sin(time * 0.003) * 0.03;
        cheeseGroup.rotation.y = time * 0.0015;

        // Actualizar controles si cámara activa es orbital
        if (activeCamera === cameraOrbital) {
          controls.update();
        }

        renderer.render(scene, activeCamera);
      }

      // Iniciar estado inicial (soporta paso_inicial arbitrario para inspección y capturas)
      const initialStep = Math.min(totalSteps, Math.max(0, Number(ENV_DATA.paso_inicial || 0)));
      currentStepFloat = initialStep;
      slider.value = initialStep;
      aplicarEstadoEnFrame(initialStep);

      // Posicionamiento inmediato de paredes en el paso inicial
      if (keyframes.length > initialStep) {
        targetMap = keyframes[initialStep].mapa;
        groupWallsA.position.y = targetMap === 0 ? wallHeight / 2 : -wallHeight * 0.8;
        groupWallsB.position.y = targetMap === 1 ? wallHeight / 2 : -wallHeight * 0.8;
      }
      requestAnimationFrame(animate);

      // Exponer API de introspección al objeto window para pruebas en navegador real
      window.VISOR_API = {
        totalSteps: totalSteps,
        keyframes: keyframes,
        setStep: function(s) {
          currentStepFloat = Math.min(totalSteps, Math.max(0, s));
          aplicarEstadoEnFrame(currentStepFloat);
        },
        getMouseCell: function() {
          return {
            r: Math.round(mouseGroup.position.z + (N - 1) / 2.0),
            c: Math.round(mouseGroup.position.x + (N - 1) / 2.0)
          };
        },
        getCatCell: function() {
          return {
            r: Math.round(catGroup.position.z + (N - 1) / 2.0),
            c: Math.round(catGroup.position.x + (N - 1) / 2.0)
          };
        },
        getMeshPositions: function() {
          return {
            mouse: { x: mouseGroup.position.x, y: mouseGroup.position.y, z: mouseGroup.position.z },
            cat: { x: catGroup.position.x, y: catGroup.position.y, z: catGroup.position.z },
            wallsA_y: groupWallsA.position.y,
            wallsB_y: groupWallsB.position.y
          };
        }
      };

      // 10. Listeners de Controles
      btnPlay.addEventListener("click", function() {
        if (keyframes.length === 0) return;
        if (currentStepFloat >= totalSteps) {
          currentStepFloat = 0;
        }
        isPlaying = !isPlaying;
        btnPlay.textContent = isPlaying ? "⏸ Pausa" : "▶ Play";
        if (isPlaying) {
          btnPlay.classList.add("active");
        } else {
          btnPlay.classList.remove("active");
        }
      });

      document.getElementById("btn-restart").addEventListener("click", function() {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        btnPlay.classList.remove("active");
        currentStepFloat = 0;
        aplicarEstadoEnFrame(0);
      });

      document.getElementById("btn-end").addEventListener("click", function() {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        btnPlay.classList.remove("active");
        currentStepFloat = totalSteps;
        aplicarEstadoEnFrame(totalSteps);
      });

      document.getElementById("btn-prev").addEventListener("click", function() {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        btnPlay.classList.remove("active");
        currentStepFloat = Math.max(0, Math.floor(currentStepFloat) - 1);
        aplicarEstadoEnFrame(currentStepFloat);
      });

      document.getElementById("btn-next").addEventListener("click", function() {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        btnPlay.classList.remove("active");
        currentStepFloat = Math.min(totalSteps, Math.floor(currentStepFloat) + 1);
        aplicarEstadoEnFrame(currentStepFloat);
      });

      slider.addEventListener("input", function() {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        btnPlay.classList.remove("active");
        currentStepFloat = Number(slider.value);
        aplicarEstadoEnFrame(currentStepFloat);
      });

      // Selector de Velocidades
      const speedBtns = document.querySelectorAll(".btn-speed");
      speedBtns.forEach(function(b) {
        b.addEventListener("click", function() {
          speedBtns.forEach(btn => btn.classList.remove("active"));
          b.classList.add("active");
          playSpeed = parseFloat(b.dataset.speed);
        });
      });

      // Selector de Cámaras
      const btnCamOrbital = document.getElementById("btn-cam-orbital");
      const btnCamCenital = document.getElementById("btn-cam-cenital");
      const btnCamReset = document.getElementById("btn-cam-reset");

      btnCamOrbital.addEventListener("click", function() {
        activeCamera = cameraOrbital;
        btnCamOrbital.classList.add("active");
        btnCamCenital.classList.remove("active");
      });

      btnCamCenital.addEventListener("click", function() {
        activeCamera = cameraCenital;
        btnCamCenital.classList.add("active");
        btnCamOrbital.classList.remove("active");
      });

      btnCamReset.addEventListener("click", function() {
        cameraOrbital.position.set(0, 9.8, 8.8);
        controls.target.set(0, 0, 0);
        cameraOrbital.lookAt(0, 0, 0);
        controls.update();
      });

      // Responsive Resize
      window.addEventListener("resize", function() {
        const w = container.clientWidth || window.innerWidth;
        const h = container.clientHeight || window.innerHeight;
        cameraOrbital.aspect = w / h;
        cameraOrbital.updateProjectionMatrix();
        cameraCenital.aspect = w / h;
        cameraCenital.updateProjectionMatrix();
        renderer.setSize(w, h);
      });
    })();
  </script>
</body>
</html>
"""

    html_final = (
        html_template.replace("___THREE_JS___", three_js)
        .replace("___ORBIT_CONTROLS___", orbit_controls)
        .replace("___ENV_DATA___", json_datos_escena)
    )

    return html_final

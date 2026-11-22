# Calles y Avenidas - Proyecto de Aprendizaje por Refuerzo (RL)

Este repositorio contiene la implementación del proyecto universitario de Aprendizaje por Refuerzo para el juego **"Calles y Avenidas"** (Gato y Ratón en un laberinto dinámico $7 \times 7$ con paredes alternantes A y B).

---

## 📋 Estructura del Proyecto

El código está organizado de forma estrictamente modular:

```text
├── reglas.yaml              # ÚNICA FUENTE DE VERDAD (reglas, paredes, recompensas e hiperparámetros)
├── config.py                # Cargador, validador estricto y generador de hash criptográfico SHA256
├── simulacion_aleatoria.py  # Simulación de 1000 partidas aleatorias y renderizado de demostración
├── DECISIONES.md            # Registro formal de diseño y resolución de ambigüedades
├── README.md                # Documentación del proyecto, estructura y guía de uso
├── main.py                  # Orquestador de experimentos y guardado reproducible
├── mapas/                   # Generación y validación de topologías de laberinto
│   ├── __init__.py
│   ├── generador.py         # Generador BFS de mapas A y B con ratio >= 1.6x
│   ├── mapas_7x7.png        # Visualización de mapas A y B oficiales
│   ├── mapas_5x5.png        # Visualización de mapas A y B prototipo
│   ├── candidatos_top5_7x7.json  # Top 5 candidatos puntuados para 7x7
│   └── candidatos_top5_5x5.json  # Top 5 candidatos puntuados para 5x5
├── entornos/                # Entorno MDP del juego y cargadores auxiliares
│   ├── __init__.py
│   ├── calles_avenidas.py   # Clase oficial CallesAvenidasEnv (Gymnasium-style)
│   ├── config_loader.py     # Puente de configuración hacia config.py
│   └── laberinto.py         # Lógica auxiliar del laberinto
├── agentes/                 # Algoritmos de RL
│   ├── __init__.py
│   ├── base.py              # Clase base abstracta AgenteBase
│   ├── dp.py                # Programación Dinámica (Iteración de Valor - Ground Truth)
│   ├── monte_carlo.py       # Control Monte Carlo (primera y cada visita)
│   ├── td.py                # Diferencias Temporales TD(0)
│   ├── q_learning.py        # Q-Learning (Off-policy TD Control)
│   └── sarsa.py             # SARSA (On-policy TD Control)
├── metricas/                # Seguimiento y evaluación cuantitativa
│   ├── __init__.py
│   ├── seguimiento.py       # Registro episodio a episodio, suavizado y exportación JSON
│   └── evaluador.py         # Evaluaciones greedy empíricas y comparación vs DP
├── resultados/              # Almacenamiento reproducible y visualizaciones
│   ├── graficos/            # Curvas de aprendizaje, mapas y partidas dibujadas
│   ├── experimentos/        # Carpetas con configuraciones y métricas JSON
│   └── simulacion_aleatoria_1000.json  # Estadísticas de 1000 partidas aleatorias
├── dashboard/               # Interfaz visual interactiva
│   └── app.py               # Dashboard en Streamlit (simulación, mapas de calor y curvas)
├── notebooks/               # Análisis académico comparativo
│   └── analisis_comparativo.ipynb  # Cuaderno Jupyter universitario
└── tests/                   # Batería de pruebas automatizadas con pytest
    ├── test_calles_avenidas_env.py  # Pruebas de CallesAvenidasEnv, BFS, step y transiciones
    ├── test_config.py       # Pruebas de validación, errores y hash SHA256 de reglas.yaml
    ├── test_entorno.py      # Pruebas de dinámicas y paredes
    ├── test_generador_mapas.py # Pruebas de condiciones topológicas de mapas A y B
    ├── test_dp.py           # Pruebas de convergencia de Bellman y valores de estado
    ├── test_agentes.py      # Pruebas de aprendizaje y persistencia de agentes
    └── test_metricas.py     # Pruebas de métricas, serialización y comparativas
```

---

## 🕹️ Entorno `CallesAvenidasEnv` (`entornos/calles_avenidas.py`)

Implementa la interfaz estándar de **Gymnasium**:
- `reset(seed=None) -> (estado, info)`
- `step(accion) -> (siguiente_estado, recompensa, terminado, truncado, info)`

### Espacio de Acciones
- `0`: Arriba $(-1, 0)$
- `1`: Abajo $(+1, 0)$
- `2`: Izquierda $(0, -1)$
- `3`: Derecha $(0, +1)$
- `4`: Girar paredes ($A \leftrightarrow B$)

### Espacio de Estados
`Estado(pos_raton, pos_gato, mapa, cooldown_restante)` con funciones biyectivas:
- `codificar_estado(estado) -> int`
- `decodificar_estado(indice) -> Estado`
- Atributo `num_estados`: $24,010$ estados para $7 \times 7$ y $3,750$ estados para $5 \times 5$.

### Métodos Principales
- `acciones_validas(estado)`: Filtra movimientos bloqueados por paredes y comprueba si el giro está disponible.
- `modelo_transicion(estado, accion)`: Distribución analítica exacta de transiciones para Programación Dinámica.
- `render(modo="human" / "ascii" / "matplotlib")`: Visualización del tablero en terminal o imagen.

---

## 🎲 Simulación de Partidas Aleatorias

Para evaluar el entorno bajo una política aleatoria uniforme en 1000 partidas:
```bash
python simulacion_aleatoria.py
```
Salida generada:
- Gráfico compuesto de la partida: `resultados/graficos/partida_aleatoria.png`
- Resumen en JSON: `resultados/simulacion_aleatoria_1000.json`

---

## 🧪 Pruebas Automatizadas con Pytest

Para verificar la integridad del entorno, reglas y algoritmos:
```bash
python -m pytest tests/
```
Todas las 45 pruebas pasan al 100%.

# Galería de Animaciones y Replays (Fase 9)

Este directorio contiene las animaciones GIF generadas para visualizar dinámicamente el comportamiento de los agentes durante y al final del entrenamiento en el entorno **Calles y Avenidas** ($7 \times 7$).

> [!WARNING]
> **Rótulo metodológico obligatorio:**  
> **"Ilustración de una partida (semilla de entorno 42; semillas de entrenamiento: QL seed3, SARSA seed0). No es evidencia estadística."**  
> Las animaciones GIF son herramientas cualitativas e ilustrativas de trayectorias individuales. La evidencia estadística rigurosa proviene exclusivamente de las evaluaciones masivas sobre 1.000 partidas deterministas (semillas de entorno 0 a 999) evaluadas para cada una de las 10 semillas oficiales, reportadas en `tabla_evidencia_10_semillas.csv` y en `notebooks/analisis.ipynb`.

---

## 1. Semillas Representativas Seleccionadas

Para cada algoritmo de control se seleccionó la semilla cuyo desempeño final ($subopt\_v\_s0$) estuvo más cercano a la mediana de sus 10 corridas oficiales:
* **Q-Learning:** `seed3` ($subopt = 6.2932$, mediana general = $5.7026$).
* **SARSA:** `seed0` ($subopt = 3.7861$, mediana general = $3.7785$).
* **Monte Carlo:** `seed2` ($subopt = 21.7292$, mediana general = $21.7532$).

---

## 2. Inventario de Archivos GIF

Todos los archivos fueron optimizados a paleta de 128 colores indexados y cuentan con un peso estrictamente menor a 10 MB (máximo registrado: ~1.00 MB):

| Archivo | Categoría | Frames | Dimensiones | Tamaño | Propósito |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qlearning_ep1.gif` | Partida Individual | 51 | $460 \times 541$ | 366.6 KB | Ep. 1 (política casi sin entrenar) |
| `qlearning_ep100.gif` | Partida Individual | 29 | $460 \times 541$ | 219.1 KB | Ep. 100 (política casi sin entrenar) |
| `qlearning_epfinal.gif` | Partida Individual | 15 | $460 \times 522$ | 126.1 KB | Ep. Final (política greedy óptima) |
| `sarsa_ep1.gif` | Partida Individual | 12 | $460 \times 541$ | 94.9 KB | Ep. 1 (política casi sin entrenar) |
| `sarsa_ep100.gif` | Partida Individual | 38 | $460 \times 541$ | 281.2 KB | Ep. 100 (política casi sin entrenar) |
| `sarsa_epfinal.gif` | Partida Individual | 17 | $460 \times 522$ | 134.2 KB | Ep. Final (política greedy óptima) |
| `montecarlo_ep1.gif` | Partida Individual | 51 | $460 \times 541$ | 368.2 KB | Ep. 1 (política casi sin entrenar) |
| `montecarlo_ep100.gif` | Partida Individual | 31 | $460 \times 541$ | 241.1 KB | Ep. 100 (política casi sin entrenar) |
| `montecarlo_epfinal.gif` | Partida Individual | 24 | $460 \times 522$ | 192.1 KB | Ep. Final (política greedy óptima) |
| `qlearning_evolucion_lado_a_lado.gif` | Evolución Histórica | 51 | $1197 \times 509$ | 912.8 KB | Evolución síncrona: Ep 1 \| 100 \| Final |
| `sarsa_evolucion_lado_a_lado.gif` | Evolución Histórica | 38 | $1197 \times 509$ | 715.5 KB | Evolución síncrona: Ep 1 \| 100 \| Final |
| `montecarlo_evolucion_lado_a_lado.gif` | Evolución Histórica | 51 | $1197 \times 509$ | 1002.0 KB | Evolución síncrona: Ep 1 \| 100 \| Final |
| `comparativo_qlearning_vs_sarsa.gif` | Comparativa Directa | 17 | $1072 \times 561$ | 331.2 KB | Comparativa QL vs SARSA (semilla entorno 42) |

---

## 3. Elementos Visuales del Entorno

Cada cuadro animado exhibe explícitamente:
* **Rótulo Metodológico en Pantalla:** En `comparativo_qlearning_vs_sarsa.gif`, figura de forma destacada:  
  `"Ilustración de una partida (semilla de entorno 42; semillas de entrenamiento: QL seed3, SARSA seed0). No es evidencia estadística"`.
* **Rótulo en Celdas Iniciales:** En los GIFs de ep. 1 y 100 figura explícitamente `(política casi sin entrenar)`.
* **Mapa de Paredes:** Muros en Azul (`#1d3557`) para Mapa A y Rojo Ladrillo (`#c1121f`) para Mapa B, con rótulo `[Mapa A]` / `[Mapa B]`.
* **Cooldown Restante:** Indicador en tiempo real del tiempo de espera para volver a girar las paredes (`Cooldown: 0 (Listo)` o `Cooldown: k`).
* **Paso y Recompensa Acumulada:** Número de paso actual y suma acumulada de recompensas ($R_{\text{acum}}$).
* **Entidades:** Ratón (`R`, triángulo azul), Gato (`G`, círculo rojo) y Salida (`S`, cuadrado verde). En caso de captura se marca una `X` roja y en caso de salida una estrella dorada `*`.

---

## 4. Evidencia Estadística Rigurosa (10 Semillas x 1.000 Partidas Greedy, Semillas de Entorno 0-999)

Frente a la naturaleza puramente ilustrativa del GIF comparativo, la siguiente tabla resume la evidencia empírica cuantitativa oficial obtenida al simular 1.000 partidas codiciosas deterministas ($\varepsilon=0$, semillas de entorno 0 a 999) para **cada una de las 10 semillas oficiales** de cada algoritmo (total 31.000 partidas evaluadas).

Las métricas reflejan la **media y desviación estándar ENTRE SEMILLAS** ($\bar{x} \pm s_{\text{entre}}$ con $N=10$ semillas):

| Algoritmo | Semillas | Pasos Medios ($\bar{p} \pm s$) | Giros Medios ($\bar{g} \pm s$) | Paso 1er Giro ($\bar{p}_1 \pm s$) | Distancia Gato 1er Giro ($\bar{d}_1 \pm s$) | Tasa de Salida | Capturas (/1.000) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\pi^*$ DP (Referencia Ground Truth)** | 1 | $14.09$ | $2.00$ | $1.00$ | $6.00$ | **100.00%** | $0.0$ (0) |
| **Q-Learning** | 10 | $16.27 \pm 0.71$ | $2.15 \pm 0.10$ | $4.00 \pm 0.63$ | $2.65 \pm 0.69$ | **100.00% $\pm$ 0.00%** | $0.0 \pm 0.0$ |
| **SARSA** | 10 | $15.49 \pm 0.72$ | $2.20 \pm 0.27$ | $1.55 \pm 0.88$ | $5.55 \pm 0.73$ | **100.00% $\pm$ 0.00%** | $0.0 \pm 0.0$ |
| **Monte Carlo** | 10 | $23.67 \pm 1.51$ | $3.31 \pm 0.19$ | $1.00 \pm 0.00$ | $6.00 \pm 0.00$ | **98.57% $\pm$ 0.70%** | $13.0 \pm 6.8$ |

*Fuente de datos oficial calculada por `scratch/calcular_evidencia_10_semillas.py` y persistida en `tabla_evidencia_10_semillas.csv`.*

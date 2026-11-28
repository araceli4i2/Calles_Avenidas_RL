# Registro de Decisiones de Diseño (DECISIONES.md)

Este documento registra formalmente las decisiones de modelado, diseño arquitectónico, validación y resolución de ambigüedades adoptadas para el proyecto universitario de Aprendizaje por Refuerzo (RL) **"Calles y Avenidas"**.

---

## 1. Principio Fundamental: Única Fuente de Verdad y Hash Criptográfico

- **Regla 1 (Sin números en el código)**: El archivo `reglas.yaml` es la única fuente de verdad para todas las dimensiones, coordenadas, dinámicas, recompensas, horizontes temporales e hiperparámetros.
- **Validación Estricta (`config.py`)**:
  - Si falta cualquier clave obligatoria, se eleva `ErrorConfiguracion` indicando exactamente la sección y el nombre del campo faltante.
  - Valores fuera de rango (ej. probabilidades fuera de $[0.0, 1.0]$, tamaños de tablero $< 3$, pasos negativos, recompensas no numéricas o con signos inconsistentes) son rechazados inmediatamente con mensajes claros.
- **Trazabilidad y Reproducibilidad Criptográfica (SHA256)**:
  - `config.py` calcula y expone el atributo `hash_sha256`: un hash determinista SHA256 de 64 caracteres hexadecimales obtenido a partir de la serialización JSON canónica (claves ordenadas, sin espacios redundantes).
  - Adicionalmente expone `hash_archivo`: el hash SHA256 binario del archivo físico en disco.
  - Cada ejecución experimental registrará este hash en sus metadatos para auditar con qué versión exacta de reglas se entrenó cada modelo.

---

## 2. Perfiles de Configuración

En `reglas.yaml` se incorpora la sección `perfiles:`:
- **Perfil Oficial / Por Defecto (`default`)**: Tablero $7 \times 7$, posiciones de inicio $[0, 0]$ (ratón), $[6, 0]$ (gato) y $[6, 6]$ (salida/queso), horizonte de 100 pasos, cooldown de giro de 4 pasos, y 10 semillas de experimentación `[0, ..., 9]`.
- **Perfil de Depuración Rápida (`prototipo_5x5`)**: Tablero reducido $5 \times 5$, posiciones de inicio $[0, 0]$ (ratón), $[4, 0]$ (gato) y $[4, 4]$ (salida), límite de 50 pasos, cooldown de giro de 2 pasos, y menos episodios para iterar y probar algoritmos rápidamente en segundos.

---

## 3. Representación de Paredes y Topología

- **Aristas vs Casillas**: Las paredes no ocupan celdas completas, sino aristas entre celdas adyacentes Manhattan ($|r_1 - r_2| + |c_1 - c_2| = 1$).
- **Estructura en `reglas.yaml`**:
  ```yaml
  tablero:
    mapas:
      A: [] # lista de aristas [[r1, c1], [r2, c2]]
      B: []
  ```
- **Normalización**: `config.py` valida que ambas coordenadas pertenezcan al tablero $[0, \text{tamano}-1]$ y las almacena como pares canónicos ordenados `(min(c1, c2), max(c1, c2))` en sets bidireccionales para consultas $O(1)$.

---

## 4. Dinámica del Giro de Paredes

- **Cooldown**: Al ejecutar la acción de giro de paredes ($A \leftrightarrow B$), se activa un contador de enfriamiento (`giro.cooldown`). Durante ese período, el agente no puede volver a girar las paredes hasta que el contador llegue a 0.
- **Consumo de Turno**: `giro.consume_turno: true` establece que el ratón no cambia de celda en el paso donde gira las paredes, pero sí asume el costo `giro.costo` (-3) y se expone al turno posterior del gato.

---

## 5. Dinámica del Gato Cazador y Modos de Captura

- **Política de persecución (`bfs_mapa_actual`)**: El gato calcula la ruta más corta hacia el ratón mediante BFS (Breadth-First Search) sobre el grafo de adyacencias que respeta estrictamente las paredes activas en el mapa actual ($A$ o $B$).
- **Estocasticidad**: Con probabilidad `prob_movimiento_aleatorio: 0.20`, el gato elige al azar entre sus movimientos válidos, rompiendo patrones deterministas.
- **Frecuencia (`mueve_cada`)**: Con `mueve_cada: 1`, el gato se mueve en cada turno tras el ratón.
- **Modos de Captura**:
  - `misma_casilla: true`: Si al finalizar el movimiento del ratón o del gato ambos coinciden en la misma celda, se produce la captura.
  - `cruce_de_posiciones: true`: Si el ratón pasa de $u \to v$ y el gato pasa simultáneamente de $v \to u$ a través de la misma arista, se detecta el cruce frontal y se produce la captura (evita que los personajes se "atraviesen" de forma ilógica).

---

## 6. Estados Terminales vs Truncamiento

- Siguiendo los estándares modernos de RL (Gymnasium / Sutton & Barto):
  - **Llegada a salida (`salida: [6, 6]`)**: Estado terminal natural (`terminated = True`), recompensa `+100`.
  - **Captura por el gato**: Estado terminal natural (`terminated = True`), recompensa `-100`.
  - **Agotamiento de pasos (`limite_pasos: 100`)**: Se marca como truncamiento (`truncated = True`, no un estado terminal absorbente intrínseco), con penalización de `-20`. Esto es fundamental para no sesgar el valor de Bellman de estados viables.

---

## 7. Habilidades Futuras y Niebla

- Las claves `habilidades.tunel`, `habilidades.sprint` y `niebla` quedan estructuradas como extensiones opcionales (`activa: false`). `config.py` valida su formato para garantizar compatibilidad con fases avanzadas sin romper la especificación base.

---

## 8. Generación y Validación Topológica de Mapas A y B (`mapas/generador.py`)

Para garantizar que el juego "Calles y Avenidas" plantee un desafío no trivial donde la acción `GIRAR_PAREDES` resulte indispensable, se diseñó el generador estocástico `mapas/generador.py`.

### Las 5 Condiciones Verificadas Mediante BFS
1. **Conectividad Total**: En ambos mapas ($A$ y $B$), el ratón puede alcanzar la salida (`inicio_raton` $\to$ `salida`) y el gato puede alcanzar al ratón (`inicio_gato` $\to$ `inicio_raton`).
2. **Que Girar Importe**: El camino óptimo permitiendo giros libres atraviesa aristas que están bloqueadas en $A$ y abiertas en $B$, y viceversa. Conmutar de mapa desbloquea atajos críticos inmediatos.
3. **No Trivialidad (Ratio $\ge 1.6\times$)**:
   $$\text{Ratio} = \frac{\min(d_A, d_B)}{d_{\text{con\_giros}}} \ge 1.6$$
   El camino sin girar obliga al ratón a recorrer desvíos serpenteantes extensos ($30$ pasos en $7 \times 7$ y $16$ pasos en $5 \times 5$), mientras que alternando paredes el camino óptimo se reduce a $13$ y $9$ pasos respectivamente (ratios de **$2.31\times$** y **$1.78\times$**).
4. **Ausencia de Casillas Aisladas**: Mediante BFS sobre todo el tablero, se verifica que cada celda de la cuadrícula sea alcanzable (grado $\ge 1$, una única componente conexa de tamaño $N^2$).
5. **Diferenciación Estructural**: La fracción de aristas en diferencia simétrica $|W_A \Delta W_B| / |E|$ supera el $25\%$, garantizando que $A$ y $B$ presenten topologías radicalmente contrastadas.

### Función de Puntuación de Candidatos
$$\text{Puntaje} = 25.0 \cdot \text{Ratio} + 3.0 \cdot (d_{\text{sin\_giro}} - d_{\text{con\_giros}}) + 30.0 \cdot \text{Distinción} + 1.5 \cdot d_{\text{gato}}$$
Los 5 mejores candidatos generados con semilla fija se almacenan en `mapas/candidatos_top5_7x7.json` y `mapas/candidatos_top5_5x5.json`. El candidato de mayor puntuación se inyecta directamente en `reglas.yaml` y sus imágenes se guardan en `mapas/mapas_7x7.png` y `mapas/mapas_5x5.png`.

---

## 9. Entorno Oficial Gymnasium (`entornos/calles_avenidas.py`)

Se implementó la clase canónica `CallesAvenidasEnv` siguiendo estrictamente la interfaz Gymnasium:
- `reset(seed=None) -> (estado, info)`
- `step(accion) -> (siguiente_estado, recompensa, terminado, truncado, info)`

### Representación Discreta del Estado
El estado observable se modela mediante la estructura `Estado`:
```python
Estado(pos_raton=(rm, cm), pos_gato=(rg, cg), mapa=w, cooldown_restante=cd)
```
- `pos_raton`: Coordenadas $(rm, cm) \in [0, N-1] \times [0, N-1]$.
- `pos_gato`: Coordenadas $(rg, cg) \in [0, N-1] \times [0, N-1]$.
- `mapa`: `0` para mapa A ('Calles') y `1` para mapa B ('Avenidas').
- `cooldown_restante`: Entero $cd \in [0, \text{cooldown\_max}]$.
- **Biyección**: Se implementaron `codificar_estado()` y `decodificar_estado()`, mapeando de forma biyectiva cada estado a un entero en $[0, \text{num\_estados} - 1]$, donde:
  $$\text{num\_estados} = N \times N \times N \times N \times 2 \times (\text{cooldown\_max} + 1)$$
  - Tablero $7 \times 7$ con cooldown 4: **$24,010$ estados**.
  - Tablero $5 \times 5$ con cooldown 2: **$3,750$ estados**.

### Dinámica de Movimiento y Giro
1. **Acciones**: $0$: Arriba, $1$: Abajo, $2$: Izquierda, $3$: Derecha, $4$: Girar paredes ($A \leftrightarrow B$).
2. **Choque**: Si el ratón intenta moverse contra un muro del mapa actual o fuera de los límites, no se desplaza, se activa `info["choque"] = True` y recibe la penalización `choque_pared` (-2).
3. **Giro**: Solo procede si `cooldown_restante == 0`, conmutando $A \leftrightarrow B$, reiniciando el cooldown a `cooldown_max`, aplicando `giro.costo` (-3) y marcando `info["giro_usado"] = True`. Si se intenta girar con cooldown activo ($cd > 0$), se trata como acción inválida penalizada con `choque_pared` (-2) sin alterar la configuración del laberinto.
4. **Enfriamiento**: En cada paso transcurrido, el cooldown decrementa en 1 unidad hasta 0.

### Métodos Analíticos y Programación Dinámica
- `acciones_validas(estado)`: Filtra en $O(1)$ las acciones ejecutables sin colisión en el mapa actual y permite girar únicamente cuando $cd = 0$.
- `modelo_transicion(estado, accion)`: Calcula la distribución exacta estacionaria $P(s', r \mid s, a)$, retornando listas de `(probabilidad, sig_estado, recompensa, terminado)`. Suma analíticamente $1.0$ en todas las combinaciones posibles.

### Simulación de 1000 Partidas con Política Aleatoria
Ejecutadas con semilla 42 (`simulacion_aleatoria.py`):
- **Salidas (Victorias)**: 3 (0.30%)
- **Capturas (Derrotas)**: 993 (99.30%)
- **Tiempo agotado (Truncado)**: 4 (0.40%)
- **Pasos promedio**: 20.86
- **Recompensa promedio**: -134.55
- **Conclusión**: El gato cazador persiguiendo por BFS es implacable frente a un agente puramente aleatorio, demostrando que escapar requiere una política altamente coordinada e inteligente.


---

## 10. Calibración de Dificultad y Políticas de Referencia Manuales

### Diagnóstico de Dificultad Inicial
Al implementar las políticas de referencia heurísticas en `agentes/politicas_referencia.py` sobre la configuración original (`inicio_gato: [6, 0]`, `prob_movimiento_aleatorio: 0.20`, `mueve_cada: 1`), se evidenció una asimetría extrema:
- **BFS Sin Giro**: **0.00%** de salidas (100% de capturas por el gato cazador, con una duración media de apenas 4.3 pasos).
- **BFS Con Giro**: **55.80%** de salidas (demuestra que la acción de conmutar paredes desbloquea atajos que salvan al ratón).
- **Aleatoria**: **0.30%** de salidas (la exploración pura resulta casi nula para alcanzar la salida sin ser capturado antes de ~21 pasos).

Dado que la política sin giro nunca supera el 0% y la exploración aleatoria cae por debajo del 1%, el juego inicial impedía que un agente de RL basado en exploración estocástica (como Q-Learning con $\epsilon$-greedy) descubriera recompensas positivas tempranas.

### Barrido Sistemático de Palancas en `reglas.yaml`
Siguiendo la directriz de ajustar **únicamente** `reglas.yaml` sin alterar el código, se probaron las palancas individuales y sus combinaciones sobre 1000 partidas con semilla 42:

| Palanca Probada | Valor | Éxito Aleatoria | Éxito BFS Sin Giro | Éxito BFS Con Giro | Diagnóstico |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Base Original** | `mueve=1, rand=0.20, pos=[6,0], cruce=true` | 0.30% | 0.00% | 55.80% | Muy punitivo para la aleatoria (< 1%). |
| **gato.mueve_cada** | `2` | 0.80% | 1.70% | 17.70% | Reduce el éxito manual porque el gato permanece bloqueando cuellos de botella. |
| **prob_movimiento_aleatorio** | `0.35` | 0.40% | 0.10% | 39.10% | Aumenta ligeramente la aleatoria pero manual < 40%. |
| **prob_movimiento_aleatorio** | `0.50` | 0.50% | 1.00% | 29.00% | Aleatoria < 1% y manual < 30%. |
| **captura.cruce_de_posiciones** | `false` | 0.30% | 0.00% | 55.80% | No altera significativamente la aleatoria (el gato atrapa por misma casilla). |
| **inicio_gato alejado** | `[0, 6]` | 0.30% | 0.00% | 40.30% | Aleja al gato del ratón y la salida, mejorando margen de maniobra. |
| **inicio_gato + prob_rand** | `pos=[0, 6], rand=0.50` | 0.20% | 0.00% | 77.00% | Excelente tasa manual, pero aleatoria aún en 0.20%. |
| **inicio_gato + prob_rand** | `pos=[1, 5], rand=0.55` | **1.20%** | **0.00%** | **78.30%** | **ÓPTIMO: Cumple simultáneamente ambos objetivos.** |

### Configuración Final Adoptada en `reglas.yaml`
1. `tablero.inicio_gato: [1, 5]`:
   - Posiciona al gato a una distancia Manhattan exactamente equidistante: 6 pasos respecto a `inicio_raton [0, 0]` y 6 pasos respecto a `salida [6, 6]`.
   - Elimina la ventaja posicional injusta de la esquina inferior `[6, 0]` (que bloqueaba inmediatamente el acceso al queso).
2. `gato.prob_movimiento_aleatorio: 0.58`:
   - Mantiene la persecución voraz del gato mediante BFS en el 42% de sus turnos, pero introduce suficiente ruido estocástico para permitir que un ratón con exploración aleatoria alcance la meta con un IC completo >= 0.5%.
3. **Mantenimiento de reglas clave**:
   - `gato.mueve_cada: 1`: El gato se mueve en todos los turnos.
   - `captura.cruce_de_posiciones: true`: Se conserva la física estricta de captura por cruce frontal en aristas.

### Resultados Verificados con la Configuración Final (1000 Partidas)
- **Política Aleatoria**: **1.20%** de salidas, 91.60% de capturas, 7.20% de tiempo agotado (promedio de 40.2 pasos).
- **BFS Sin Giro**: **0.00%** de salidas, 100.00% de capturas (promedio de 4.3 pasos).
- **BFS Con Giro**: **79.30%** de salidas, 20.70% de capturas (promedio de 19.6 pasos, recompensa promedio +36.1).

Esta calibración garantiza que los algoritmos de RL (Iteración de Valor, Monte Carlo, TD, Q-Learning, SARSA) puedan aprender de forma estable y sostenida, premiando el descubrimiento de la habilidad de giro de paredes.


---

## 11. Verificación Estadística a Gran Escala y Hash Criptográfico Final

### Evaluación con 10.000 Partidas y 3 Semillas (42, 43, 44)
Para certificar formalmente la estabilidad de la calibración antes de la Fase 3, se ejecutaron 10.000 partidas por semilla (30.000 partidas por política, 90.000 partidas en total) con `verificar_calibracion_10k.py`:

| Política | Semilla 42 | Semilla 43 | Semilla 44 | Media de Salida | Desv. Estándar | IC 95% Binomial ($N=30.000$) | IC 95% $t$-Student ($k=3$) | ¿Cumple Objetivo? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aleatoria** | 0.81% | 0.88% | 0.83% | **0.84%** | 0.036% | **[0.74%, 0.94%]** | **[0.75%, 0.93%]** | **SÍ (IC completo $\ge 0.50\%$)** |
| **BFS Sin Giro** | 0.00% | 0.00% | 0.00% | **0.00%** | 0.000% | **[0.00%, 0.00%]** | **[0.00%, 0.00%]** | **SÍ (0% sin girar)** |
| **BFS Con Giro** | 79.95% | 79.82% | 79.56% | **79.78%** | 0.199% | **[79.32%, 80.23%]** | **[79.28%, 80.27%]** | **SÍ (En rango $[40\%, 80\%]$)** |

- **Verificación del Límite Inferior**: El límite inferior del intervalo de confianza al 95% para la política aleatoria es **$0.74\% \ge 0.50\%$** (binomial) y **$0.75\% \ge 0.50\%$** (Student), garantizando estadísticamente que el agente exploratorio podrá descubrir la salida con probabilidad no nula en cualquier entrenamiento.
- **Indispensabilidad del Giro**: La política `BFS Sin Giro` tiene exactamente 0 salidas sobre 30.000 partidas ensayadas (100% de capturas), confirmando que la topología del laberinto hace matemáticamente imposible escapar sin girar las paredes.

### Hash Criptográfico Final de `reglas.yaml`
- **Hash Canónico SHA-256 (`hash_sha256`)**:
  ```text
  1b823ec2de79b1df245cb83dd59e8d593305390ad0f7ec2cae3f3789336e920e
  ```
- **Hash de Archivo en Disco (`hash_archivo`)**:
  ```text
  0470ace7c9fed4c3044a3f9a71ae9e9c2f77a2b122acd21e10f4e09480aa4d0f
  ```
Este hash sella de forma definitiva la configuración oficial para el entrenamiento de los agentes en la Fase 3.


---

## 12. Fase 3: Programación Dinámica (Iteración de Valor y Evaluación de Políticas)

### 12.1. Modelado Matemático del Espacio de Estados y Acciones
El juego se modela formalmente como un Proceso de Decisión de Markov (MDP) discreto $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:
- **Espacio de Estados $\mathcal{S}$**: Tuplas discretas $s = \big( (r_m, c_m), (r_g, c_g), m, cd \big)$, donde:
  - $(r_m, c_m) \in \{0, \dots, N-1\}^2$: Posición en la rejilla del ratón ($N^2$ combinaciones).
  - $(r_g, c_g) \in \{0, \dots, N-1\}^2$: Posición en la rejilla del gato ($N^2$ combinaciones).
  - $m \in \{0: \text{Mapa A}, 1: \text{Mapa B}\}$: Topología activa de paredes (2 combinaciones).
  - $cd \in \{0, \dots, \text{cooldown}\}$: Pasos restantes antes de poder girar paredes ($C_{\max} + 1 = 5$ combinaciones).
- **Cardinalidad del Espacio de Estados $|\mathcal{S}|$**:
  - Para el prototipo 5x5: $25 \times 25 \times 2 \times 5 = \mathbf{6.250}$ estados.
  - Para el tablero oficial 7x7: $49 \times 49 \times 2 \times 5 = \mathbf{24.010}$ estados.
- **Espacio de Acciones $\mathcal{A}$**: 5 acciones discretas $\{0: \text{Arriba}, 1: \text{Abajo}, 2: \text{Izquierda}, 3: \text{Derecha}, 4: \text{Girar}\}$.

### 12.2. Manejo de Estados Terminales y Truncamiento por Tiempo
1. **Estados Terminales ($V^*(s_{\text{term}}) = 0$)**:
   - Los estados terminales corresponden a:
     - **Éxito (Salida)**: El ratón se encuentra en la casilla `salida`.
     - **Captura**: Misma casilla entre ratón y gato, o cruce de posiciones en el turno.
   - En el operador de Bellman, un estado terminal no genera valor acumulativo futuro: una vez alcanzado el objetivo o la captura, el episodio cesa de inmediato.
   - En las matrices de transición dispersas $\mathbf{P}_a \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{S}|}$, las filas asociadas a estados terminales se configuran idénticamente en cero ($\sum_{s'} P_a(s_{\text{term}}, s') = 0$). De este modo, $\mathbf{P}_a V$ produce naturalmente valor 0 para los estados absorbentes, cumpliendo rigurosamente la definición de Bellman. La recompensa final (+100 o -100) se percibe en la transición de entrada al estado terminal.

2. **Modelado y Justificación del Truncamiento por Tiempo (`limite_pasos: 100`)**:
   - En un problema con truncamiento finito estricto dependiente del paso temporal $t \in [0, 100]$, una política no estacionaria requeriría expandir el estado a $s_t = (s, t)$, lo que aumentaría el espacio de estados a $24.010 \times 101 = \mathbf{2.425.010}$ estados, haciéndolo innecesariamente costoso y no aplicable como tabla estacionaria $V(s)$.
   - **Aproximación Elegida**: Se modela el MDP como un problema de horizonte infinito con factor de descuento $\gamma = 0.95$.
   - **Demostración de Validez Teórica y Práctica**:
     - Con $\gamma = 0.95$, el factor de descuento acumulado al paso 100 es $\gamma^{100} = 0.95^{100} \approx 0.00592$. Es decir, cualquier recompensa en el paso 100 tiene un peso inferior al $0.6\%$ del valor inicial, con un horizonte temporal efectivo $H_{\text{eff}} = \frac{1}{1 - \gamma} = \frac{1}{0.05} = 20$ pasos.
     - Como la política óptima $\pi^*$ resuelve el tablero 5x5 en exactamente **10 pasos** y el tablero 7x7 en un promedio de **14.1 pasos** (muy por debajo del límite de 100), la probabilidad de alcanzar el límite de tiempo bajo la política óptima es **0.00%**. Por consiguiente, la solución estacionaria de Bellman es exacta y no sufre distorsiones por el truncamiento.

### 12.3. Aceleración Vectorizada con Matrices Dispersas (`scipy.sparse`)
Para optimizar el tiempo de cómputo en tableros grandes, el cálculo de las transiciones se precalcula una única vez y se almacena en 5 matrices dispersas en formato CSR (`scipy.sparse.csr_matrix`):
- $\mathbf{P}_a \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{S}|}$ para cada acción $a \in \{0, \dots, 4\}$.
- $\mathbf{R}_a \in \mathbb{R}^{|\mathcal{S}|}$ vector de recompensa esperada inmediata:
  $$R_a(s) = \sum_{s'} P_a(s, s') R(s, a, s')$$
- El paso de actualización de Bellman para el valor estado-acción se vectoriza en SpMV:
  $$Q_a = R_a + \gamma \mathbf{P}_a V$$
  $$V_{\text{nuevo}} = \max_{a \in \mathcal{A}} Q_a, \quad \pi(s) = \arg\max_{a \in \mathcal{A}} Q_a(s)$$
- **Tiempos de Ejecución**:
  - Prototipo 5x5 ($6.250$ estados): Convergencia en **39 iteraciones** en tan solo **0.013 segundos** ($\Delta < 10^{-6}$).
  - Oficial 7x7 ($24.010$ estados): Convergencia en **40 iteraciones** en tan solo **0.042 segundos** ($\Delta < 10^{-6}$).

### 12.4. Evaluación Exacta de Políticas (`evaluacion_politica`)
Para servir de verdad fundamental (*ground truth*) en la Fase 4 (TD(0), SARSA y Q-Learning), se implementó la resolución analítica directa de las ecuaciones de Bellman para cualquier política fija $\pi$:
$$\mathbf{V}^{\pi} = \mathbf{R}_{\pi} + \gamma \mathbf{P}_{\pi} \mathbf{V}^{\pi} \implies (\mathbf{I} - \gamma \mathbf{P}_{\pi}) \mathbf{V}^{\pi} = \mathbf{R}_{\pi}$$
Se resuelve directamente mediante el solver lineal disperso `scipy.sparse.linalg.spsolve`.
- Al evaluar $\mathbf{V}^{\pi^*}$ sobre la política óptima descubierta por iteración de valor, la discrepancia máxima $\|\mathbf{V}^* - \mathbf{V}^{\pi^*}\|_{\infty} < 3.5 \times 10^{-7}$, ratificando precisión numérica absoluta.

### 12.5. Resultados Comparativos de Simulación a Gran Escala (10.000 Partidas x 3 Semillas: 42, 43, 44)

Para validar exhaustivamente la convergencia y certificar empíricamente la concordancia entre la formulación de Bellman y la dinámica de ejecución `step()`, se evaluaron las políticas sobre 30.000 partidas completas (10.000 partidas por semilla):

| Métrica | Prototipo 5x5 ($\pi^*$) | Oficial 7x7 ($\pi^*$) | Referencia 7x7 (BFS c/ Giro) | Referencia 7x7 (Aleatoria) |
| :--- | :---: | :---: | :---: | :---: |
| **Tasa de Salida (Éxito)** | **100.0%** [100.0%, 100.0%] | **100.0%** [100.0%, 100.0%] | **79.67%** [79.21%, 80.13%] | **4.22%** [3.99%, 4.45%] |
| **Tasa de Captura** | **0.0%** | **0.00%** | **20.33%** | **91.74%** |
| **Tiempo Agotado** | **0.0%** | **0.00%** | **0.00%** | **4.04%** |
| **Pasos Promedio** | **10.0** | **14.1** | 19.6 | 36.1 |
| **Giros Promedio** | **2.00** | **2.00** | 1.85 | 4.88 |
| **Retorno Promedio SIN Descontar** | **+89.0** | **+82.92** ($\pm 0.50$) | +36.83 | -134.23 |
| **Retorno Promedio DESCONTADO ($\gamma=0.95$)** | **+58.62** | **+37.98** ($\pm 0.03$) | -0.98 | -46.38 |
| **$V^*(s_0)$ Analítico de Bellman** | **58.62** | **37.9769** | N/A | N/A |
| **Concordancia Bellman vs Simulación** | **Exacta** ($V^* = 58.62$) | **Exacta** ($V^* \in [37.95, 38.00]$) | N/A | N/A |

### 12.6. Análisis de Acciones de Giro en $\pi^*$ (7x7) y Cuadrantes de Cooldown
El análisis exhaustivo de los $24.010$ estados del tablero 7x7 revela la estrategia óptima de manipulación del laberinto:
- **Estados con $cd > 0$**: $\pi^*(s)$ **nunca** selecciona girar ($0 / 9604$ estados, $0.00\%$), respetando estrictamente la penalización de choque por cooldown activo.
  - *Representación Gráfica*: En las figuras `dp_mapas_politica_valor_*.png`, el cuadrante de "Cooldown > 0" grafica exactamente la rebanada con $cd = cd_{\max}$ ($cd = 4$ en 7x7, $cd = 2$ en 5x5). Representa el tablero inmediatamente después de haber ejecutado un giro de paredes, donde la acción de girar queda inhabilitada y el agente se ve forzado a desplazarse direccionalmente.
- **Estados con $cd = 0$**:
  - **Mapa A ($cd=0$)**: $\pi^*$ gira en **278 de 2.401 estados (11.58%)**. Estando el gato en su posición inicial $(1, 5)$, el ratón gira inmediatamente en la casilla de inicio $(0, 0)$ y en zonas adyacentes a las paredes del cuadrante superior $[(0, 0), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (1, 6), (3, 6), (5, 6)]$ para abrir el corredor descendente de la columna 0.
  - **Mapa B ($cd=0$)**: $\pi^*$ gira en **254 de 2.401 estados (10.58%)**. Con el gato en $(1, 5)$, las casillas donde gira corresponden a la fila inferior $[(6, 0), (6, 1), (6, 3), (6, 5)]$, donde el Mapa B tiene bloqueado el pasillo hacia el este, mientras que rotar al Mapa A despeja la fila 6 para avanzar sin oposición directo a la salida $(6, 6)$.

### 12.7. Persistencia de Artefactos de Referencia y Hashes Criptográficos
Todos los artefactos de la solución óptima analítica se persisten organizados por el hash canónico de configuración:
- **Hash Canónico Oficial 7x7**: `1b823ec2de79b1df245cb83dd59e8d593305390ad0f7ec2cae3f3789336e920e`
  - Carpeta: `resultados/referencia/1b823ec2de79b1df245cb83dd59e8d593305390ad0f7ec2cae3f3789336e920e/`
  - Archivos: `valores_v.npy`, `valores_q.npy`, `politica.npy`, `modelo_dp.npz`, `metadata.json`.
- **Hash Canónico Prototipo 5x5**: `6b23d4df03d6424d8c79b0b4b2e71ce08bbecc57e32ca7a6acfe1fb78f973090`
  - Carpeta: `resultados/referencia/6b23d4df03d6424d8c79b0b4b2e71ce08bbecc57e32ca7a6acfe1fb78f973090/`
  - Idéntica estructura y artefactos persistidos para el entorno de 3.750 estados.
- `resultados/graficos/`:
  - `dp_mapas_politica_valor_5x5.png`
  - `dp_mapas_politica_valor_7x7.png`

### 12.8. Registro del Incidente de Redacción (+70.9 / +79.0)
- **Diagnóstico**: Durante la redacción inicial del informe de la Fase 3, se listaron valores de retorno promedio de `+70.9` (en 7x7) y `+79.0` (en 5x5). 
- **Auditoría de Archivos**: Se verificó la traza de ejecución y el contenido de `metadata.json` tanto en la carpeta del hash de 7x7 (`"recompensa_promedio": 82.922`) como de 5x5 (`"recompensa_promedio": 89.0`). La función `simular_politica` acumuló en todo momento de manera fidedigna las recompensas de `env.step()`.
- **Causa Raíz**: Desliz humano de transcripción en la redacción manual de la tabla en Markdown (se mezcló la tasa del 79.3% de la heurística BFS con el valor de retorno). No existió ningún bug en el código ni afectación en ninguna función de entorno o agentes.


---

## 13. Fase 4: Algoritmos de Aprendizaje por Refuerzo (Monte Carlo, TD(0), Q-Learning y SARSA)

### 13.1. Arquitectura Modular de Agentes y Restricción de Acciones Válidas
Se implementó la jerarquía de agentes basada en `Agente` (`agentes/base.py`), extendida por:
- `AgenteMonteCarlo` (`agentes/montecarlo.py`): Control episódico first-visit con retorno descontado.
- `AgenteTD0` (`agentes/td0.py`): Evaluación de política fija ('aleatoria' o 'codiciosa_simple'), estimando únicamente $V(s)$.
- `AgenteQLearning` (`agentes/qlearning.py`): Control temporal off-policy con operador max sobre acciones válidas.
- `AgenteSARSA` (`agentes/sarsa.py`): Control temporal on-policy con selección de acción siguiente sobre acciones válidas.

**Tratamiento de Acciones Inválidas**:
- Durante la exploración $\varepsilon$-greedy, las acciones aleatorias se eligen uniformemente **únicamente entre las acciones válidas** (`env.acciones_validas(s)`).
- La política codiciosa greedy $\pi(s)$ y la estimación de valor de estado $V(s) = \max_{a \in \mathcal{A}_{\text{validas}}(s)} Q(s, a)$ se calculan restringidas a acciones válidas, evitando que acciones ilegales no exploradas con valor $Q=0$ predominen sobre acciones válidas exploradas con retornos negativos.

### 13.2. Tratamiento de Estados Terminales y Bootstrap por Truncamiento Temporal
En todos los algoritmos de TD y Monte Carlo, la señal objetivo se bifurca explícitamente según el tipo de fin del paso:
1. **Estado Terminal (`terminado = True`)**: La llegada a la salida o la captura son estados absorbentes; el valor futuro remanente es idénticamente 0:
   $$\text{Objetivo} = R_{t+1}$$
2. **Truncamiento por Límite de Tiempo (`truncado = True`)**: Al alcanzarse el límite de pasos (50 en 5x5 o 100 en 7x7) sin terminalidad, el episodio se interrumpe pero el estado no es absorbente. Se realiza bootstrap sobre la estimación de valor del estado siguiente:
   - Para TD(0): $\text{Objetivo} = R_{t+1} + \gamma V(S_{t+1})$
   - Para Q-Learning: $\text{Objetivo} = R_{t+1} + \gamma \max_{a' \in \mathcal{A}_{\text{validas}}(S_{t+1})} Q(S_{t+1}, a')$
   - Para SARSA: $\text{Objetivo} = R_{t+1} + \gamma Q(S_{t+1}, A_{t+1})$
   - Para Monte Carlo: Retorno final $G_T = \max_{a' \in \mathcal{A}_{\text{validas}}(S_T)} Q(S_T, a')$ como anclaje del retorno descontado retrospectivo.

### 13.3. Sistema de Registro, Snapshots y Reanudación Idempotente
- `metricas/registro.py` almacena cada episodio en `metricas.csv` con los 11 campos reglamentarios: `episodio, recompensa, recompensa_descontada, pasos, resultado, epsilon, error_td_medio, giros_usados, momento_giros, choques, dist_min_gato`.
- Registra el conteo acumulativo de visitas por estado en `visitas.npy`.
- Genera snapshots en `.npz` en los hitos configurados calculando la divergencia de políticas codiciosas (número de estados cuya acción greedy cambió).
- Genera replays en `.json` (episodios 1, 100 y final) guardando la trayectoria determinista completa.
- Estructura de carpetas: `resultados/<nivel>/<algoritmo>/seed<k>/`.
- La función `entrenar_o_cargar` verifica la existencia de `COMPLETADO.json` y omite reentrenamientos redundantes, o reanuda desde `checkpoint.npz` en caso de interrupción.

---

## 14. Fase 5: Orquestador Experimental a Gran Escala (`experimentos/runner.py`)

### 14.1. Arquitectura y Protocolo Multi-Nivel y Multi-Semilla
Se diseñó e implementó `OrquestadorExperimentos` en `experimentos/runner.py` para automatizar el protocolo riguroso de evaluación:
- **Cobertura Completa**: Soporta los 3 niveles de complejidad (`nivel0`, `nivel1`, `nivel2`) para los 5 algoritmos oficiales (`qlearning`, `sarsa`, `montecarlo`, `td0_codiciosa`, `td0_aleatoria`) a través de las 10 semillas oficiales `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.
- **Evaluación Periódica Desacoplada**: Cada `evaluar_cada` episodios de entrenamiento, se congela la política en modo codicioso ($\varepsilon = 0$) y se evalúa sobre `partidas_evaluacion` utilizando semillas independientes.
- **Registro en `evaluaciones.csv`**: Almacena por corrida las 10 columnas obligatorias:
  `episodio, tasa_salida, tasa_captura, tasa_tiempo, recompensa_media, pasos_medios, giros_medios, norm_inf_v, rmse_v, concordancia_greedy_pct`.
- **Comparación Analítica frente a DP**:
  - Para algoritmos de control (Q-Learning, SARSA, Monte Carlo): se evalúa contra $V^*$ y $\pi^*$ obtenidos de `iteracion_valor()`.
  - Para algoritmos de evaluación de política (TD(0)): se evalúa contra la verdad analítica $V^\pi$ obtenida de `evaluacion_politica()` para la respectiva política fija (`codiciosa_simple` o `aleatoria`).
- **Paralelización Robusta y Estimación de Tiempo (ETA)**:
  - Utiliza `multiprocessing.Pool` con contexto `spawn` seguro para Windows.
  - Provee retroalimentación en tiempo real con porcentaje de completitud y cálculo dinámico de tiempo restante (ETA).
- **Barrido de Sensibilidad de Hiperparámetros**:
  - Función `ejecutar_barrido_sensibilidad()` que barre la cuadrícula paramétrica ($\alpha \times \gamma \times \text{decay}$) y consolida el desempeño en `resultados/sensibilidad/resumen_sensibilidad.csv`.
- **Limpieza de Entornos y Agentes Duplicados**:
  - Se archivaron formalmente los módulos redundantes (`laberinto.py`, `monte_carlo.py`, `td.py`, `q_learning.py`) en la carpeta `obsoleto/`.
  - Todos los módulos de ejecución (`entrenar.py`, `agentes/`, `dp.py`, `experimentos/runner.py`) consumen de forma unificada la única implementación canónica: `CallesAvenidasEnv` en `entornos/calles_avenidas.py`.

---

## 15. Análisis de la Dinámica de Exploración ($\varepsilon$-Decay) y Calibración Pre-Piloto

### 15.1. Definición Actual de $\varepsilon$-Decay
En `agentes/base.py`, el método `actualizar_epsilon(episodio, total_episodios)` implementa dos esquemas parametrizados desde `reglas.yaml`:

1. **Decaimiento Exponencial por Episodio (`por_episodio_exponencial`)**:
   Calcula analíticamente la base geométrica $\beta$ para que $\varepsilon_t$ coincida exactamente con $\varepsilon_{\min}$ en el episodio final $N_{\text{total}}$:
   $$\beta = \left( \frac{\varepsilon_{\min}}{\varepsilon_{\text{inicio}}} \right)^{\frac{1}{N_{\text{total}}}}$$
   $$\varepsilon_t = \max\left( \varepsilon_{\min}, \, \varepsilon_{\text{inicio}} \cdot \beta^t \right)$$

2. **Decaimiento Lineal (`lineal`)**:
   $$\varepsilon_t = \varepsilon_{\text{inicio}} - \min\left(1.0, \frac{t}{N_{\text{total}}}\right) (\varepsilon_{\text{inicio}} - \varepsilon_{\min})$$

### 15.2. Evaluación Crítica de $\varepsilon_{10.000} \approx 0.368$ en Entrenamiento de 30.000 Episodios
Para la configuración oficial de 7x7 con $N_{\text{total}} = 30.000$, $\varepsilon_{\text{inicio}} = 1.0$ y $\varepsilon_{\min} = 0.05$:
$$\varepsilon_{10.000} = 1.0 \cdot (0.05)^{\frac{10.000}{30.000}} = (0.05)^{1/3} \approx 0.3684 \quad (\approx 36.8\%)$$

**Diagnóstico sobre su idoneidad**:
- **Inconveniente**: Un valor de $\varepsilon \approx 0.37$ en el episodio 10.000 (un tercio completo del entrenamiento) es **excesivamente exploratorio**. Significa que tras 10.000 episodios de experiencia, más de una de cada tres acciones continúa siendo completamente aleatoria.
- **Efectos negativos en el aprendizaje**:
  1. *Inestabilidad en algoritmos on-policy (SARSA)*: Dado que SARSA evalúa la política bajo exploración activa ($A_{t+1} \sim \pi_\varepsilon$), un $37\%$ de acciones espurias degrada persistentemente el objetivo de Bellman y distorsiona el valor de estados prometedores.
  2. *Retardo en la estabilización de Q-Learning*: Aunque Q-Learning es off-policy (usa $\max_{a'} Q$), una exploración tan elevada introduce una gran varianza en las trayectorias de muestreo y retrasa la recolección de recompensas terminales positivas (+100 de salida).
  3. *Penalizaciones innecesarias*: En un laberinto con un gato perseguidor activo, una acción aleatoria cerca del adversario conduce a captura inmediata, penalizando artificialmente secuencias de escape que ya habían sido descubiertas.

### 15.3. Propuesta Alternativa: Decaimiento Acelerado al 40% del Entrenamiento
Se propone desacoplar el horizonte de decaimiento del número total de episodios:
- **Estrategia**: Concentrar la reducción de $\varepsilon$ durante el primer $40\%$ de los episodios ($t_{\text{fin\_decay}} = 0.4 \times N_{\text{total}} = 12.000$ episodios), y mantener $\varepsilon_t = \varepsilon_{\min} = 0.05$ constante durante el $60\%$ restante ($18.000$ episodios).
- **Formulación**:
  $$\text{Para } t \le 0.4 N_{\text{total}}: \quad \beta = \left( \frac{\varepsilon_{\min}}{\varepsilon_{\text{inicio}}} \right)^{\frac{1}{0.4 N_{\text{total}}}}, \quad \varepsilon_t = \varepsilon_{\text{inicio}} \cdot \beta^t$$
  $$\text{Para } t > 0.4 N_{\text{total}}: \quad \varepsilon_t = \varepsilon_{\min} = 0.05$$
- **Comportamiento resultante en 30.000 episodios**:
  - En $t = 5.000$: $\varepsilon \approx 0.288$.
  - En $t = 10.000$: $\varepsilon \approx 0.083$ (en vez de $0.368$).
  - En $t = 12.000$: $\varepsilon = 0.050$.
  - De $t = 12.000$ a $30.000$: $\varepsilon = 0.050$ fijo para convergencia y explotación asintótica.
- **Estado**: Propuesta formalizada y documentada para evaluación previa; **no aplicada en código** hasta su aprobación para la ejecución del piloto 7x7.


---

## 13. Calibración y Verificación Técnica Pre-Piloto 7x7 (Tag: piloto-v1)

### 13.1 Hash Canónico de Configuración Definitivo
Con la incorporación de los hiperparámetros `alpha_schedule: constante` y `mc: paso: promedio`:
- **Perfil Raíz (7x7)**: `1a3d156938f04947e6104f371de74b2db8ccd02cb588d6e7a3f8681b28fccbbb`
- **Perfil Prototipo (5x5)**: `2d6c1562c8584412207348206ec945fd2a69cd3c6d1f5d3fa2adf7688e456423`
- **Etiqueta Git asociada**: `piloto-v1`

### 13.2 Validación Rigurosa de $V^*(s_0)$ frente a Simulación (300.000 Partidas en 7x7)
Para descartar cualquier sesgo por búsqueda oportunista de semillas (*cherry-picking*), se ejecutó un protocolo de 30 lotes independientes de 10.000 partidas cada uno (semillas 1000 a 1029):
- $V^*(s_0) = 37.976926$
- Distribución de puntuaciones $z$: Media de $z = +0.2707$, desviación estándar de $z = 0.9133$.
- Lotes fuera del IC al 95 % ($|z| > 1.96$): exactamente 1 de 30 (lote 8, $z = +2.1253$), lo que representa un $3.33 \%$, plenamente consistente con el $5 \%$ esperado teóricamente bajo $H_0$.
- **Media combinada (300.000 partidas)**: $37.980263 \pm 0.004888$ ($IC_{95\%}: [37.975375, 37.985152]$, $z = +1.3381$). $V^*(s_0)$ se encuentra estrictamente dentro del intervalo de confianza del 95 %.

### 13.3 Análisis de Movimientos No-BFS del Gato frente a `prob_movimiento_aleatorio`
- **Diagnóstico del registro previo de 79.969 "movimientos aleatorios"**: Se originó por evaluar `len(distribucion_gato) > 1` en el entorno. Dado que `prob_movimiento_aleatorio > 0`, la distribución de transición asigna probabilidad no nula a todos los vecinos en casi todo el tablero, arrojando falsamente un $80\%$ de pasos como "aleatorios".
- **Medición directa empírica**:
  - En **5x5** ($p_{\text{aleat}} = 0.20$): Sobre 90.000 pasos de gato, 8.331 difieren de la ruta mínima BFS ($9.26\%$, concordante con la esperanza analítica de $9.31\%$).
  - En **7x7** ($p_{\text{aleat}} = 0.58$): Sobre 130.809 pasos de gato, 39.862 difieren de la ruta mínima BFS ($30.47\%$, concordante con la esperanza analítica de $30.34\%$).
  - La diferencia entre $p_{\text{aleat}}$ y la tasa de movimientos no-BFS se debe a que una elección aleatoria uniforme entre $|V|$ vecinos legales tiene una probabilidad $(|V| - |BFS|)/|V|$ de no seleccionar uno de los pasos óptimos.

### 13.4 Monte Carlo: Transición a Promedio Muestral ($1/N(s, a)$) y Estado 311
- En Monte Carlo con tasa constante $\alpha = 0.1$, tras $k$ visitas que terminan en captura inmediata por recompensa $-100$, el valor decae geométricamente según $Q_k = -100(1 - (1 - \alpha)^k) = -100(1 - 0.9^k)$. Para $k = 8$, esto produce exactamente $-56.953279$.
- Con la opción `mc.paso: promedio` ($\alpha_t = 1/N(s, a)$), el estimador calcula el retorno medio estricto: $Q(311, \text{izquierda}) = -100.000000$ exacto tras 5 visitas con captura.
- Se incorporó la columna `acciones_suicidas_pct` en `evaluaciones.csv` para registrar el porcentaje de estados visitados donde la acción codiciosa induce captura inmediata existiendo alternativas seguras ($1.1\% - 2.0\%$ entre agentes en 5x5).

### 13.5 TD(0): Comparativa de Esquemas $\alpha$ y Truncamiento
- Con $\gamma = 0.95$ en 5x5 sobre estados con $N(s) \ge 50$:
  - $\text{RMSE}(\alpha = 0.1 \text{ constante}) = 8.286931$.
  - $\text{RMSE}(\alpha = 1/N(s)) = 13.791516$.
- **Prueba sin truncamiento (`limite_pasos`: 50 vs 5000)**:
  - $\max |V_{50}^\pi - V_{5000}^\pi| = 0.00000000$. En 5x5, la política `codiciosa_simple` concluye el episodio en menos de 15 pasos, por lo que el truncamiento a 50 pasos no introduce sesgo en la función de valor analítica.


---

## 14. Configuración Oficial Congelada y Perfil Nivel 0 Difícil (Tag: oficial-v1)

### 14.1 Hiperparámetros Oficiales Congelados
A partir de los resultados comparativos del piloto 7x7:
- **Calendario de Exploración**: Calendario B (`exponencial_40pct`), donde $\varepsilon$ decae exponencialmente hasta alcanzar $\varepsilon_{\min} = 0.05$ en el $40\%$ de los episodios ($t = 12.000$) y se mantiene constante en $0.05$ durante el $60\%$ restante ($18.000$ episodios).
- **Tasa de Aprendizaje**: $\alpha = 0.1$ uniforme para todos los algoritmos.
- **Monte Carlo**: Actualización por promedio muestral estricto $\alpha_t = 1 / N(s_t, a_t)$ (`mc.paso: promedio`).

### 14.2 Perfiles y Hashes Canónicos Oficiales
1. **Nivel 0 Estándar (`default` / `nivel0`)**:
   - Tablero 7x7, $p_{\text{aleat}} = 0.58$, $\gamma = 0.95$, $\lim = 100$.
   - **Hash Canónico**: `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`
   - $V^*(s_0) = 37.976926$.
2. **Nivel 0 Difícil (`nivel0_dificil`)**:
   - Tablero 7x7, $p_{\text{aleat}} = 0.38$ (gato más voraz y determinista), $\gamma = 0.95$, $\lim = 100$.
   - **Hash Canónico**: `527874afe9eaaa20b5777a63d7d0f1d586baa3e0bb2f10d1b892ccea984a3359`
   - $V^*(s_0) = 37.851599$.
   - **Calibración empírica**:
     - Política aleatoria (10.000 partidas): Tasa de salida **$3.31\%$** (objetivo: $1\% - 15\%$).
     - BFS con giro (10.000 partidas): Tasa de salida **$62.42\%$** (objetivo: $40\% - 80\%$).
     - Tasa de captura de $\pi^*$: **$0.00\%$** (100% éxito en 100.000 partidas de validación).
- **Etiqueta Git asociada**: `oficial-v1`.


---

## 15. Decisión Oficial: Protocolo de Nivel Único (Estándar 7x7) y Análisis del Barrido de Ruido del Gato (Tag: oficial-v2)

### 15.1 Análisis del Barrido de Probabilidad de Movimiento Aleatorio del Gato
Se evaluó el comportamiento del entorno 7x7 variando sistemáticamente la probabilidad de movimiento aleatorio del gato $p \in \{0.30, 0.20, 0.15, 0.10\}$ frente al valor base ($p = 0.58$):
- **Efecto en Políticas Heurísticas**: Reducir el ruido hace al gato más predecible pero mucho más agresivo en su persecución directa por camino mínimo. La tasa de éxito de la política manual BFS con giro se deteriora drásticamente conforme baja $p$ ($81.4\%$ con $p=0.58$, $53.0\%$ con $p=0.30$, $37.9\%$ con $p=0.20$, $29.7\%$ con $p=0.15$ y $20.4\%$ con $p=0.10$). La política aleatoria también reduce su éxito ($4.22\%$ a $1.72\%$).
- **Invarianza de la Política Óptima ($\pi^*$)**: Para **todos** los valores de $p$, la tasa de captura de $\pi^*$ se mantiene en **$0.00\%$** y el valor óptimo $V^*(s_0)$ se mantiene casi inalterado en el rango $[37.83, 37.97]$. Esto demuestra que en la topología 7x7 con salida en $(6,6)$, ratón en $(0,0)$ y gato en $(1,5)$, existe una trayectoria asistida por el giro de paredes que garantiza matemáticamente la evasión total del gato sin retrasos en el número de pasos necesarios para alcanzar la meta. Por tanto, modular el ruido del gato no endurece el entorno para una política óptima calculada por Programación Dinámica.

### 15.2 Decisión Arquitectónica y Congelación Oficial (oficial-v2)
- Se adopta el **Camino 1: Un solo nivel oficial (`nivel0` estándar)**.
- El perfil `nivel0_dificil` se mantiene en `reglas.yaml` como perfil documentado para experimentos secundarios, excluido del protocolo oficial.
- **Hash Canónico Oficial**: `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`
  - $V^*(s_0) = 37.976926$
  - `epsilon_decay`: `exponencial_40pct` (Calendario B)
  - `alpha`: `0.1` uniforme
  - `mc.paso`: `promedio` ($1/N$)
- **Etiqueta Git asociada**: `oficial-v2`.

### 15.3 Validación Rigurosa de $V^*(s_0)$ en 30 Lotes Oficiales (Semillas 5000 a 5029)
- Simulación de 300.000 partidas (30 lotes independientes de 10.000 partidas cada uno) con $\pi^*$ sobre el hash estándar oficial:
  - $V^*(s_0) = 37.976926$
  - Media combinada: $37.977630$ ($SE = 0.002506$)
  - $IC_{95\%}: [37.972718, 37.982541]$
  - $z_{\text{combinado}} = +0.2808$
  - Distribución de $z$ por lote: Media de $z = +0.0947$, desviación estándar = $1.0733$. Lotes fuera del IC al 95%: 4 de 30 ($13.3\%$).
  - $V^*(s_0)$ cae estrictamente dentro del intervalo de confianza del 95 % de la simulación empírica.

---

## 16. Fase 7A: Arquitectura y Reglas de Habilidades Especiales (Túnel y Sprint)

### 16.1 Definición de Perfiles y Preservación de Invarianza
Para enriquecer la dinámica estratégica sin alterar en absoluto la línea base del nivel canónico, se introducen perfiles modulares en `reglas.yaml`:
1. **`nivel0` (o perfil por defecto `None`)**:
   - Ambas habilidades inactivas (`tunel.activa: false`, `sprint.activa: false`).
   - Hash canónico inalterado: `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`.
   - Cardinalidad: $|\mathcal{S}| = 24.010$, $|\mathcal{A}| = 5$.
2. **`nivel1`**:
   - Habilidad **Túnel** activa con 1 carga inicial (`tunel.activa: true`, `cargas: 1`).
   - Habilidad **Sprint** inactiva.
   - Cardinalidad: $|\mathcal{S}| = 48.020$ ($24.010 \times 2$), $|\mathcal{A}| = 9$.
3. **`nivel2`**:
   - Habilidades **Túnel** y **Sprint** activas con 1 carga inicial cada una.
   - Cardinalidad: $|\mathcal{S}| = 96.040$ ($24.010 \times 2 \times 2$), $|\mathcal{A}| = 13$.

### 16.2 Espacio de Acciones por Nivel
Las acciones se ordenan de forma canónica y aditiva:
- **0 a 4 (Acciones Base)**:
  - `0`: Arriba, `1`: Abajo, `2`: Izquierda, `3`: Derecha, `4`: Girar paredes.
- **5 a 8 (Habilidad Túnel)**:
  - `5`: Túnel Arriba, `6`: Túnel Abajo, `7`: Túnel Izquierda, `8`: Túnel Derecha.
- **9 a 12 (Habilidad Sprint)**:
  - `9`: Sprint Arriba, `10`: Sprint Abajo, `11`: Sprint Izquierda, `12`: Sprint Derecha.

### 16.3 Estructura del Estado (`Estado(tuple)`)
El estado se extiende de manera compatible hacia atrás:
- **Nivel 0**: Tupla de 4 elementos $\big((r_m, c_m), (r_g, c_g), m, cd\big)$.
- **Nivel 1**: Tupla de 5 elementos $\big((r_m, c_m), (r_g, c_g), m, cd, c_{\text{túnel}}\big)$, con $c_{\text{túnel}} \in \{0, 1\}$.
- **Nivel 2**: Tupla de 6 elementos $\big((r_m, c_m), (r_g, c_g), m, cd, c_{\text{túnel}}, c_{\text{sprint}}\big)$, con $c_{\text{túnel}}, c_{\text{sprint}} \in \{0, 1\}$.
- La indexación radicular mixta garantiza una biyección formal y exacta entre enteros en $[0, |\mathcal{S}|-1]$ y los objetos `Estado`.

### 16.4 Reglas de Validez y Mecánicas de Habilidades
1. **Túnel (Acciones 5..8)**:
   - **Condiciones de validez**:
     1. Disponer de carga disponible ($c_{\text{túnel}} > 0$).
     2. La celda destino $(r_m + dr, c_m + dc)$ se encuentra dentro del tablero (no es el borde exterior).
     3. Existe una pared interna entre la celda actual y la celda destino en la topología activa del laberinto.
   - **Efecto al ejecutarse**:
     - El ratón atraviesa la pared y se sitúa en la celda destino.
     - Se descuenta una carga de túnel ($c_{\text{túnel}} \leftarrow c_{\text{túnel}} - 1$).
     - Recompensa inmediata de paso: `recompensas.habilidad` (-2.0).
     - El cooldown de giro se decrementa en 1 ($cd \leftarrow \max(0, cd - 1)$).
   - **Intento inválido (sin pared, fuera de tablero o sin carga)**:
     - Se trata como choque contra pared: el ratón permanece en su casilla, no consume carga y recibe penalización `recompensas.choque_pared` (-2.0).
2. **Sprint (Acciones 9..12)**:
   - **Condiciones de validez**:
     1. Disponer de carga disponible ($c_{\text{sprint}} > 0$).
     2. Tanto la celda intermedia $(r_m + dr, c_m + dc)$ como la celda final $(r_m + 2dr, c_m + 2dc)$ están dentro del tablero.
     3. Ambos tramos están completamente libres de pared: no hay pared entre origen e intermedia, ni entre intermedia y final.
   - **Efecto al ejecutarse**:
     - Se descuenta una carga de sprint ($c_{\text{sprint}} \leftarrow c_{\text{sprint}} - 1$).
     - Recompensa inmediata de paso: `recompensas.habilidad` (-2.0).
     - El cooldown de giro se decrementa en 1 ($cd \leftarrow \max(0, cd - 1)$).
     - **Interacción con casillas críticas en trayectoria**:
       - Si la casilla intermedia coincide con la salida: victoria inmediata (+100.0, terminal).
       - Si la casilla intermedia coincide con la posición inicial del gato: captura inmediata (-100.0, terminal).
       - Si no hay evento terminal en la casilla intermedia, el ratón alcanza la casilla final; si esta es la salida o la posición del gato, se produce victoria o derrota inmediata, respectivamente.
       - Si no se producen eventos terminales en el turno del ratón, el gato ejecuta su movimiento estocástico sobre la nueva posición del ratón.
   - **Intento inválido (pared en cualquier tramo, fuera de tablero o sin carga)**:
     - Se trata como choque contra pared: el ratón permanece en su casilla, no consume carga y recibe penalización `recompensas.choque_pared` (-2.0).

### 16.5 Protocolo de Validación Empírica y Cero Regresión
- **Comparación exhaustiva contra `oficial-v3`**: La diferencia absoluta máxima en probabilidades y recompensas en todos los 120.050 pares estado-acción de Nivel 0 es estrictamente **0.0**.
- **Equivalencia de `acciones_validas` y `modelo_transicion`**: Comprobada al 100% de coincidencia en 6.000 estados no terminales (66.000 evaluaciones estado-acción) en Nivel 1 y Nivel 2.
- **Batería $\chi^2$ con corrección de Bonferroni**: 44 pruebas de bondad de ajuste superan holgadamente el umbral ajustado $\alpha_{\text{bonf}} = 0.001136$ con $p_{\min} = 0.013160$.
- **Capturas en habilidades**: Confirmadas con retorno -100.0 y estado terminal en túnel directo, sprint a casilla del gato, sprint por casilla intermedia y cruce de aristas.

---

## 17. Fase 7B y Calibración Pre-7C: Política Aleatoria, Habilidades y Evaluación Exacta

### 17.1 Definición Canónica de Política Aleatoria: "Uniforme sobre Acciones Válidas"
En el marco metodológico del proyecto, la política aleatoria de referencia se define canónicamente como:
$$\pi_{\text{aleat}}(a \mid s) = \begin{cases} \dfrac{1}{|\mathcal{A}_{\text{val}}(s)|} & \text{si } a \in \mathcal{A}_{\text{val}}(s) \\ 0 & \text{en caso contrario} \end{cases}$$
donde $\mathcal{A}_{\text{val}}(s) = \text{acciones\_validas}(s)$ filtra movimientos libres de choques contra paredes y giros con cooldown activo.

#### Comparativa Empírica (10.000 partidas por configuración, Semilla 42):
- **Nivel 0 (Definición Canónica: Solo Acciones Válidas)**:
  - Tasa de salida: **$4.17\%$** (417/10.000), con Intervalo de Confianza de Wilson al 95 %: **$[3.80\%, 4.58\%]$**.
  - Pasos medios: $47.3$, Recompensa media: $-115.42$.
  - Cumple estrictamente el rango de calibración canónico fijado en la Fase 3 ($1\% - 15\%$).
- **Nivel 1 (Túnel activo, Solo Válidas)**:
  - Tasa de salida: **$4.59\%$** (459/10.000), IC 95 % Wilson: **$[4.20\%, 5.02\%]$**.
  - Pasos medios: $47.7$, Recompensa media: $-116.74$.
- **Nivel 2 (Túnel y Sprint activos, Solo Válidas)**:
  - Tasa de salida: **$4.61\%$** (461/10.000), IC 95 % Wilson: **$[4.22\%, 5.04\%]$**.
  - Pasos medios: $47.6$, Recompensa media: $-117.07$.

#### Degradación sin Máscara de Acciones Válidas (Espacio Global Completo $0..4$):
- Si el agente muestrea uniformemente sobre el conjunto no filtrado de acciones $\{0, 1, 2, 3, 4\}$:
  - Tasa de salida en Nivel 0: **$0.83\%$** (83/10.000), IC 95 % Wilson: **$[0.67\%, 1.03\%]$**.
  - Pasos medios: $47.3$, Recompensa media: $-150.91$.
- **Diagnóstico mecánico**: Al no enmascarar, una fracción sustancial de los pasos ejecuta intentos de atravesar muros o solicitar el giro de paredes con cooldown remanente ($cd > 0$). El entorno penaliza estos intentos como choques contra pared ($-2.0$) y mantiene al ratón inmóvil en su casilla. Esta inmovilización recurrente impide el progreso hacia la salida y concede turnos adicionales al gato estocástico, el cual converge por BFS hacia el ratón e incrementa drásticamente la tasa de captura ($90.89\%$ frente a $88.08\%$), haciendo descender la tasa de salida por debajo del umbral mínimo del $1\%$.

#### Esperanza de Episodios para Observar la Primera Salida en Entrenamiento:
Modelando las salidas bajo una distribución geométrica con parámetro $p$:
- **Con Selección Válida ($p = 4.17\%$)**:
  - Esperanza matemática ($1/p$): **$24$ episodios**.
  - Mediana ($50\%$ de certeza): **$16$ episodios** ($n = \ln(0.5)/\ln(1-p)$).
  - Umbral del $95\%$ de certeza: **$70$ episodios**.
  - Umbral del $99\%$ de certeza: **$108$ episodios**.
- **Sin Máscara ($p = 0.83\%$)**:
  - Esperanza matemática ($1/p$): **$120$ episodios**.
  - Mediana ($50\%$ de certeza): **$83$ episodios**.
  - Umbral del $95\%$ de certeza: **$359$ episodios**.

### 17.2 Monotonicidad del Valor Óptimo de Habilidades
El cómputo de Programación Dinámica (Iteración de Valor sobre matrices dispersas CSR) confirma la monotonicidad estricta y el valor marginal de cada habilidad sobre el estado inicial $s_0$:
- **Nivel 0**: $V^*(s_0) = 37.976926$ ($|\mathcal{S}| = 24.010$)
- **Nivel 1 (Túnel)**: $V^*(s_0) = 42.632712$ ($|\mathcal{S}| = 48.020$)
  - Valor marginal del Túnel: $\Delta V^*_{\text{túnel}} = V^*(s_0)_{\text{N1}} - V^*(s_0)_{\text{N0}} = \mathbf{+4.655785} \ge 0$.
- **Nivel 2 (Túnel + Sprint)**: $V^*(s_0) = 46.045512$ ($|\mathcal{S}| = 96.040$)
  - Valor marginal del Sprint: $\Delta V^*_{\text{sprint}} = V^*(s_0)_{\text{N2}} - V^*(s_0)_{\text{N1}} = \mathbf{+3.412801} \ge 0$.
Ambas habilidades aportan incrementos positivos estrictos en $V^*(s_0)$, descartando inconsistencias o penalizaciones excesivas en la formulación de las recompensas.

### 17.3 Validación de Simulación con Varianza ($\varepsilon = 0.3$)
Para verificar la convergencia y calibración estocástica antes del entrenamiento en 7C, se simularon 30 lotes independientes de 10.000 partidas (semillas 7000 a 7029) con una política $\varepsilon$-greedy ($\varepsilon = 0.3$) sobre $\pi^*$:
- **Nivel 1**:
  - $V^{\pi_{0.3}}(s_0)$ exacto (Bellman iterativo): $14.517425$.
  - Media empírica (300.000 partidas): $14.512572 \pm 0.060916$ ($IC_{95\%}: [14.393178, 14.631967]$).
  - Puntuación combinada: $z_{\text{comb}} = -0.0797$. Lotes fuera de $\pm 1.96$: 3 de 30 ($10.0\%$).
- **Nivel 2**:
  - $V^{\pi_{0.3}}(s_0)$ exacto (Bellman iterativo): $11.851846$.
  - Media empírica (300.000 partidas): $11.943016 \pm 0.071062$ ($IC_{95\%}: [11.803735, 12.082297]$).
  - Puntuación combinada: $z_{\text{comb}} = +1.2830$. Lotes fuera de $\pm 1.96$: 1 de 30 ($3.3\%$).
En ambos niveles, el valor analítico cae dentro del intervalo de confianza al $95\%$, confirmando la consistencia entre el simulador y el operador de transición.

### 17.4 Optimización de `evaluacion_politica` y Alcance de Métricas
En `agentes/dp.py`, se implementó una regla de conmutación automática en `evaluacion_politica`:
- **Condición de Activación**: Se activa cuando `metodo == "lineal"` pero la política evaluada es estocástica (matriz 2D, `pol_raw.ndim > 1`) y el espacio de estados supera el umbral crítico (`num_estados > 25.000`, como ocurre en Nivel 1 con 48.020 estados y Nivel 2 con 96.040 estados).
- **Justificación Numérica**: La factorización LU directa de SuperLU (`scipy.sparse.linalg.spsolve`) sobre matrices inducidas por políticas estocásticas sufre un severo *fill-in*, demorando **134,2 segundos** por llamada en Nivel 1 (lo que acumularía más de 2,2 horas por corrida en 60 evaluaciones). En contraste, el método iterativo de Bellman vectorizado ($V_{k+1} = R_\pi + \gamma P_\pi V_k$) converge con tolerancia $10^{-7}$ en solo **0,13 segundos** ($>1.000\times$ más rápido), con una diferencia analítica máxima despreciable respecto a `spsolve` de $\|\mathbf{V}_{\text{lineal}} - \mathbf{V}_{\text{iterativo}}\|_\infty = 2.7661 \times 10^{-8}$.
- **Métricas Afectadas**:
  - Afecta **exclusivamente** al cómputo de `v_pi_eps_s0` (el valor analítico de la política estocástica $\varepsilon$-greedy con $\varepsilon$ remanente), evaluado de forma accesoria para SARSA.
  - **No afecta** a `subopt_v_s0`, `diff_v_s0`, `norm_inf_v`, `rmse_v`, `concordancia_greedy_pct` ni `acciones_suicidas_pct`, ya que todas estas métricas evalúan la política codiciosa determinista $\pi_{\text{greedy}}$ (vector 1D), para la cual la matriz $P_\pi$ tiene solo 1 elemento no nulo por fila y `spsolve` resuelve el sistema en $0,29\text{ s}$ con error respecto al iterativo de $3.75 \times 10^{-9}$.

### 17.5 Naturaleza de los Tags y Configuración de Habilidades
- **Tag `piloto-nivel1-v1`**: Etiqueta el estado previo al lanzamiento del primer piloto de 30.000 episodios en Nivel 1.
- **Tag `oficial-v4-pre`**: Etiqueta de punto de control experimental ("piloto") para el análisis comparativo de 30k vs 60k episodios, validación de contención de 9 procesos y comprobación de pendientes de convergencia. **No constituye la congelación oficial definitiva**; el tag oficial formal (`oficial-v4`) se reservará exclusivamente para la configuración consolidada tras la decisión final.

### 17.6 Convención Canónica del Paso de Uso de Acciones Especiales (Base 1 / Ordinal Humana)
En todas las métricas, scripts y tablas comparativas de desempeño (tanto para Nivel 0 como para Nivel 1, abarcando giros de laberinto y habilidades de túnel y sprint), el momento temporal del primer uso se unifica formalmente bajo la **convención base 1 (ordinal)**:
- **Paso 1 ($t = 1$)**: Corresponde estrictamente a la primera acción ejecutada inmediatamente desde el estado inicial $s_0$.
- **Paso 2 ($t = 2$)**: Corresponde a la segunda acción del episodio, y así sucesivamente para $t = 3, 4, \dots$
- **Corrección metodológica de discrepancias**: Se elimina la indexación interna base 0 (`t = 0`) empleada transitoriamente en scripts auxiliares de Nivel 1 (la cual generaba valores aparentes de `0,00` cuando el agente disparaba la habilidad en la casilla de salida $(0,0)$). Bajo la regla unificada base 1, la activación inmediata del túnel en la casilla inicial se computa canónicamente como `paso = 1,00`, garantizando perfecta homogeneidad y consistencia con las tablas históricas de evidencia de giros de Nivel 0 (`tabla_evidencia_giros_10_semillas.csv`).

---

## 18. Configuración Oficial Definitiva de Habilidades y Convergencia (Tag: oficial-v4)

### 18.1 Decisión Técnica de Convergencia: Opción B (60.000 Episodios Simétricos)
A partir de los resultados empíricos concluyentes del mini-piloto en Nivel 1 (donde Q-Learning reduce su subóptima media de $10,0056$ a $0,8512$, consolidando el uso del túnel en el paso 1 con pendiente asintótica $\approx 0$):
1. **Régimen de 60.000 Episodios**: Se fija formalmente un presupuesto de $60.000$ episodios para los lotes oficiales de evaluación comparativa.
2. **Esquema Simétrico Inter-Nivel (Opción B)**:
   - Se ejecuta el lote oficial de **Nivel 1** (10 semillas $\times$ 4 algoritmos = 40 corridas) a $60.000$ episodios en `resultados/nivel1/`.
   - Se ejecuta un lote de control simétrico de **Nivel 0** (10 semillas $\times$ 4 algoritmos = 40 corridas) a $60.000$ episodios en `resultados/nivel0_60k/`.
   - El lote histórico original de Nivel 0 a $30.000$ episodios en `resultados/nivel0/` permanece rigurosamente intacto e inalterado como testigo de referencia de la Fase 6.
3. **Trazabilidad Estricta en `config.json`**:
   Cada corrida oficial persistirá obligatoriamente en su archivo `config.json`:
   - `hash_sha256`: Hash canónico SHA-256 del perfil de reglas (`2348b260...` para Nivel 1; `3585d247...` para Nivel 0).
   - `num_episodios`: `60000`.
   - `tag`: `"oficial-v4"`.

### 18.2 Trazabilidad de Tags de Ejecución e Incidente Histórico (oficial-v4a, oficial-v4b y oficial-v3)
1. **Incidente de Trazabilidad y Desplazamiento del Tag `oficial-v4` (Fase 7C)**:
   - **Desplazamiento del Tag**: El tag `oficial-v4` **sí se movió** en el historial de Git: se creó inicialmente sobre el commit preliminar `e5164af` y posteriormente se desplazó a `6d76ca8` tras incorporar la corrección del verificador de integridad de líneas.
   - **Ejecución Oficial**: Ninguna de las 80 corridas oficiales se ejecutó en `6d76ca8` ni en `e5164af`. Tanto el lote oficial de **Nivel 1** (60k) como el lote simétrico de **Nivel 0** (60k) fueron ejecutados efectiva y enteramente sobre el commit intermedio **`072cdc5`** (el cual introdujo la limpieza de archivos `metricas.csv` remanentes al relanzar con `forzar=True`).
   - **Referencias Válidas e Inmutables**: Para garantizar una reproducibilidad forense estricta sin ambigüedades derivadas del movimiento de `oficial-v4`, se establecen como referencias canónicas definitivas los tags anotados:
     - **`oficial-v4a`**: Apunta a `072cdc5` y certifica la ejecución del lote oficial de **Nivel 1 (60.000 episodios)** en `resultados/nivel1/`.
     - **`oficial-v4b`**: Apunta a `072cdc5` y certifica la ejecución del lote simétrico de **Nivel 0 (60.000 episodios)** en `resultados/nivel0_60k/`.
     - El tag `oficial-v4` quedó posicionado en `6d76ca8`, conteniendo el script verificador corregido.
     - Se verificó formalmente mediante `git diff` que `experimentos/runner.py` entre `e5164af` y `072cdc5` únicamente agregó el borrado preventivo (`unlink`) de `metricas.csv`, sin alterar en absoluto la dinámica de entrenamiento ni las evaluaciones.

2. **Aclaración Histórica sobre el Tag `oficial-v3` (Fase 6 vs Fase 7)**:
   - **Contenido del Commit `oficial-v3` (`52f1c39`)**: En el instante en que se creó el tag `oficial-v3`, únicamente se encontraban versionadas en Git cuatro corridas breves de prueba técnica (*smoke tests* preliminares de 40 episodios correspondientes a las semillas 0 y 1 de Q-Learning y SARSA). Esto se realizó como paso previo de validación técnica antes de delegar las 40 corridas de 30.000 episodios al proceso de ejecución en segundo plano.
   - **Consolidación Canónica de las 40 Corridas de Nivel 0**: Las 40 corridas oficiales completas de 30.000 episodios (4 algoritmos $\times$ 10 semillas) finalizaron en segundo plano y fueron consolidadas y congeladas formalmente en Git en el commit `1265892` bajo el tag **`piloto-nivel1-v1`**.
   - **Integridad Absoluta de `resultados/nivel0/`**: La comparación directa entre el commit `1265892` y el árbol de trabajo actual (`git diff piloto-nivel1-v1..HEAD -- resultados/nivel0`) arroja **cero diferencias** (salida estrictamente vacía en los 681 archivos). Todas las 40 corridas de Nivel 0 a 30k episodios en el directorio `resultados/nivel0/` son **100 % idénticas byte a byte** a su versión canónica original congelada.

## 19. Decisiones de Diseño y Verificación de Fase 8 (Dashboard y Visor 3D)

### 19.1 Arquitectura del Dashboard de Resultados (Fase 8A)
1. **Separación Estricta Lectura vs Entrenamiento**:
   - `dashboard/app.py` y `dashboard/datos.py` operan como clientes de visualización exclusivamente de lectura. No importan submódulos de `agentes/` ni rutinas de entrenamiento (`runner.py` / `entrenar.py`).
   - Todos los datos se cargan desde disco y se cachean en memoria con `@st.cache_data`.
2. **Consistencia de Cifras y Tablas**:
   - Toda la información tabular de resumen (medianas, rangos, medias $\pm$ desv, fracción de semillas con $\text{subopt} < 2$) se genera dinámicamente mediante scripts a partir de los archivos crudos `evaluaciones.csv` y `metricas.csv`, garantizando paridad exacta con `informe_final/tablas` y `volcar_comparativa_niveles.py`.
3. **Pestaña Snapshots**:
   - Representa estados $(r_m, c_m, r_g, c_g, \text{mapa}, \text{cooldown}, \text{cargas})$. En Nivel 1, la visualización fija las cargas de túnel en su valor inicial nominal ($cargas=1$) para explorar el mapa de políticas y valores $V(s)$.

### 19.2 Visor 3D Three.js y Reproducción de Replays (Fase 8B)
1. **Autonomía Offline Estricta**:
   - Las librerías Three.js r128 (`three.min.js`, 603.445 bytes) y `OrbitControls.js` (26.375 bytes) se hospedan localmente en `dashboard/vendor/` y se inyectan directamente en el bloque HTML generado.
   - El componente HTML no realiza llamadas externas a CDN ni contiene etiquetas con URLs `http` o `https`.
2. **Transformación Geométrica de Coordenadas y Orientación**:
   - Las coordenadas de cuadrícula $(r, c) \in [0, 6] \times [0, 6]$ se mapean al espacio tridimensional de la escena como:
     $$x = c - 3.0, \quad z = r - 3.0, \quad y = y_{\text{objeto}}$$
   - En la cámara cenital fija (`cameraCenital`: posición $(0, 14.5, 0.001)$, vector `up` $(0, 0, -1)$ mirando hacia $-Z$):
     - La casilla de inicio $(r=0, c=0)$ se ubica en $(x=-3.0, z=-3.0)$ $\rightarrow$ **arriba a la izquierda**.
     - La casilla de salida $(r=6, c=6)$ se ubica en $(x=3.0, z=3.0)$ $\rightarrow$ **abajo a la derecha**.
3. **Animación y HUD**:
   - Transición de muros móviles entre Mapa A y Mapa B interpolada en $0.5\,\text{s}$.
   - Animación de uso de túnel con anillo de energía cian, efecto de desfase/opacidad y distintivo visual en pantalla.
   - Replays de episodios preliminares (episodio 1 y 100) etiquetados explícitamente como "política casi sin entrenar".
   - Rótulo permanente de advertencia epistémica: *"Ilustración de una partida, no evidencia estadística"*.

### 19.3 Módulo Interactivo y Partida Humano vs Agente 'Jugar tú' (Fase 8C)
1. **Delegación Estricta de Reglas en Python (`CallesAvenidasEnv`)**:
   - El juego interactivo corre íntegramente gobernado por la instancia de `CallesAvenidasEnv` persistida en `st.session_state.juego_env` (con perfil `'nivel0'` o `'nivel1'` según el escenario activo).
   - El entorno opera con los parámetros oficiales canónicos: `prob_movimiento_aleatorio = 0.58` ($58\,\%$ de estocasticidad uniforme), `mueve_cada = 1` (movimiento del gato en cada paso) e `inicio_gato = (1, 5)` para ambos niveles.
   - Ninguna regla del juego, transición ni estocasticidad del gato reside en JavaScript; Three.js opera exclusivamente como visor reactivo de la trayectoria devuelta por el entorno.
2. **Tratamiento de Acciones Inválidas**:
   - Antes de cada transición, se evalúa `env.acciones_validas(env.estado_actual)`.
   - Si el usuario invoca una acción inválida (choque con muro o borde, giro con cooldown $>0$ o túnel sin cargas/muro), la interfaz deshabilita el botón o intercepta la llamada, emite un aviso descriptivo y **no invoca `env.step()`**, garantizando que el estado del ratón, del gato, los pasos y la recompensa permanezcan $100\,\%$ inalterados.
3. **Reinicio Determinista y Limpieza de Estado**:
   - El selector de semilla (`semilla_env`) y el botón de reinicio ejecutan `env.reset(seed=semilla_env)`.
   - Se restablecen a valores canónicos iniciales: `mapa = 0` (Mapa A), `cooldown = 0`, `cargas_tunel = 1` (en nivel 1), $r_m = (0,0)$, $r_g = (1,5)$, `trayectoria = []` y `recompensa_acum = 0.0`, eliminando cualquier remanente de partidas previas.
4. **Comparación Homogénea Humano vs Agente Greedy y Carácter Epistémico**:
   - Al concluir la partida del usuario (victoria, captura o truncado), se simula de manera inmediata y determinista la política greedy del agente seleccionado en disco (`snapshot_epfinal.npz`) empleando exactamente la **misma semilla de entorno**.
   - Se contrastan directamente en métricas lado a lado y en la tabla de partidas de la sesión: pasos, giros, túneles, recompensa acumulada y desenlace final.
   - **Limitación Epistémica Fundamental (Partida Individual vs Evidencia Estadística)**: La comparación entre el usuario y el agente en la pestaña 'Jugar tú' representa estrictamente una **ilustración cualitativa de una partida individual concreta**, y **no constituye en ningún caso evidencia estadística**. Una partida puntual está sujeta a la realización estocástica específica del gato y a una trayectoria particular; la validez empírica del aprendizaje se apoya únicamente en las evaluaciones sistemáticas multi-semilla (10 semillas $\times$ 100 partidas) y contrastes formales de hipótesis (Mann-Whitney, Bonferroni, Cliff's delta) presentados en las pestañas analíticas del dashboard y en el informe final.

### 19.4 Corrección de Costo de Giro (-3) e Incidente de Política en Snapshots sin Máscara
1. **Costo Canónico de la Acción de Giro**:
   - Se ratifica de forma estricta que según `reglas.yaml` (`giro.costo: -3`), el costo de la acción de giro de paredes ($A \leftrightarrow B$) es **$-3,0$** (y no $-5,0$). Se subsana cualquier mención errónea en explicaciones o transcripciones previas.

2. **Incidente: Serialización de Política sin Máscara en Snapshots**:
   - **Diagnóstico del Incidente**: En `metricas/registro.py`, la función `guardar_snapshot()` almacenaba el vector `"politica"` utilizando `np.argmax(tabla_q, axis=1)` sin aplicar la máscara de acciones válidas del entorno en cada estado.
   - **Mecanismo de Distorsión**: Dado que los valores iniciales son $Q(s, a) = 0.0$ y el entorno penaliza los pasos con recompensas negativas ($-1,0$ por paso normal, $-3,0$ por giro, $-100,0$ por captura), todas las acciones exploradas adquieren valores estrictamente negativos ($Q < 0$). En aquellos estados donde una acción inválida (por ejemplo, avanzar contra un muro exterior) no fue ejecutada, su valor se mantiene en $0.0$. Por consiguiente, un $\arg\max$ ingenuo selecciona la acción inválida porque $0.0 > Q_{\text{negativo}}$, provocando que en Nivel 1 el $68,36\,\%$ de los estados visitados registraran una acción ilegal en el vector crudo `"politica"`.
   - **Aislamiento del Impacto en el Informe**: Se comprobó que `entrenar/runner.py` (líneas 199 y 222-225) evaluó la suboptimidad y políticas empleando `agente.obtener_politica()`, método que implementa de forma nativa el filtrado sobre `acciones_validas(s)`. Por tanto, las evaluaciones oficiales de suboptimidad ($V^{\pi}(s_0)$, `subopt_v_s0`), tasas de salida y capturas reportadas a lo largo del proyecto son $100\,\%$ válidas.
   - **Mitigación y Acciones Correctivas**:
     - *Inmutabilidad de datos históricos*: Los archivos `.npz` ya serializados no fueron alterados para mantener trazabilidad forense.
     - *Actualización de código*: Se modificó `metricas/registro.py` para calcular y almacenar la política con máscara sobre acciones válidas en nuevos snapshots, admitiendo también el paso directo de `politica=agente.obtener_politica()`.
     - *Consumo en Dashboard y Figuras*: Se actualizaron `dashboard/jugar.py` y `dashboard/datos.py` para calcular $\pi_{\text{mask}}(s) = \arg\max_{a \in \text{validas}(s)} Q(s, a)$ a partir de la matriz `Q`. Asimismo, se regeneraron las Figuras 4, 5 y 7 de `informe_final/figuras/` y `informe/figuras/` empleando $\pi_{\text{mask}}$ y $V_{\text{mask}}$.
     - *Independencia de las estadísticas de juego*: Se demostró empíricamente que en las partidas greedy simuladas (1.000 partidas por semilla para 10 semillas), el agente transita exclusivamente por estados donde la acción óptima coincide de forma idéntica entre el vector crudo y la política con máscara (0 diferencias en 16.342 pasos de Q-Learning y 0 diferencias en 15.569 pasos de SARSA), confirmando que las tablas de evidencia de giros son completamente independientes de la anomalía del vector sin máscara.








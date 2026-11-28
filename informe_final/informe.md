# Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico "Calles y Avenidas"

**Autor:** Equipo de Investigación en Aprendizaje por Refuerzo  
**Fecha:** 28 de noviembre de 2026  
**Entorno Canónico:** Calles y Avenidas (Hash SHA256: `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`)  
**Escenarios Evaluados:** `n0-30k` (`resultados/nivel0`), `n0-60k` (`resultados/nivel0_60k`), `n1-60k` (`resultados/nivel1`), y `nivel2` (solo referencia analítica DP)  
**Tags del Repositorio:** `piloto-v1`, `oficial-v1`, `oficial-v2`, `oficial-v3`, `oficial-v3-analisis`, `oficial-v4a`, `oficial-v4b`, `informe-final-v1`, `informe-final-v2`, `informe-final-v3`  

---

## 1. Resumen

Este informe presenta la evaluación experimental de cuatro algoritmos de aprendizaje por refuerzo libre de modelo (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) frente a la solución exacta de Programación Dinámica (Value Iteration de Bellman) en el entorno estocástico *Calles y Avenidas*. La investigación abarca tres escenarios experimentales completos de aprendizaje: **Nivel 0 a 30 000 episodios** (`n0-30k`, 24010 estados, 5 acciones), **Nivel 0 a 60 000 episodios** (`n0-60k`), y **Nivel 1 a 60 000 episodios** (`n1-60k`, 48020 estados con túnel ortogonal, 9 acciones), complementados con la solución exacta de Programación Dinámica para **Nivel 2** (96040 estados con túnel diagonal, 13 acciones).

### Conclusiones Principales Permitidas por la Evidencia Experimental:
1. **Seguridad en entrenamiento:** SARSA sufre significativamente menos capturas durante el entrenamiento que Q-Learning en los tres escenarios evaluados. Bajo la prueba bilateral de Mann-Whitney con corrección de Bonferroni ($m = 6$, $\alpha_{\text{bonf}} = 0.008333$), la reducción de capturas en los últimos 1 000 episodios es concluyente y de efecto máximo: en `n0-30k` (2.4 frente a 26.8, $p_{\text{bonf}} = 0.00142$, Cliff's $d = -0.98$), en `n0-60k` (0.4 frente a 20.6, $p_{\text{bonf}} = 0.00078$, Cliff's $d = -1.00$) y en `n1-60k` (3.3 frente a 14.9, $p_{\text{bonf}} = 0.00107$, Cliff's $d = -1.00$).
2. **Calidad de la política aprendida (suboptimalidad $V^*(s_0) - V^{\pi}(s_0)$):** En Nivel 0 existe una tendencia favorable a SARSA frente a Q-Learning tanto a 30k (3.9014 $\pm$ 1.7029 frente a 5.5133 $\pm$ 1.8388, $p_{\text{raw}} = 0.0640$) como a 60k (1.3568 $\pm$ 0.3130 frente a 2.2130 $\pm$ 0.6983, $p_{\text{raw}} = 0.0091$), pero ambos contrastes resultan **no concluyentes** tras aplicar la corrección de Bonferroni ($p_{\text{bonf}} = 0.3841$ en 30k y $p_{\text{bonf}} = 0.0547$ en 60k, situándose este último en la franja marginal de tendencia). En Nivel 1 a 60k, el contraste formal es igualmente no concluyente ($p_{\text{bonf}} = 1.0000$) y la distribución de SARSA es marcadamente **bimodal**: 4 de 10 semillas (Grupo A) convergen a políticas de alta calidad con uso del túnel (mediana 0.7970, rango [0.6001, 0.9240]), mientras que 6 de 10 semillas (Grupo B) quedan atrapadas en un patrón de giro local en $s_0$ (mediana 7.0427, rango [6.2710, 8.2045]), arrojando para SARSA N1 una mediana global de 6.3185 (rango [0.6001, 8.2045], media 4.5184 $\pm$ 3.2606), frente a Q-Learning N1 con mediana 0.9371 (rango [0.7408, 2.2552], media 1.0505 $\pm$ 0.4417).
3. **Desempeño asintótico de Monte Carlo:** Monte Carlo de primera visita queda sistemáticamente alejado del óptimo analítico en todos los escenarios ($subopt \approx 20-23$: 20.77 $\pm$ 2.84 en `n0-30k`, 20.20 $\pm$ 3.12 en `n0-60k`, y 23.19 $\pm$ 2.73 en `n1-60k`); el mecanismo causal exacto de este estancamiento permanece no demostrado empíricamente.
4. **Hipótesis H5:** No resulta evaluable limpiamente entre niveles debido a la presencia de factores confundidos (**tamaño + túnel confundidos**); el Nivel 2 se incorpora exclusivamente como cota teórica de Programación Dinámica.
5. **Concordancia ponderada con máscara con $\pi^*$:** Se reporta estrictamente mediante la **concordancia ponderada con máscara** (QL: 74.40%, SARSA: 75.70%, MC: 66.96%) junto al criterio de casi equivalencia $\Delta Q^* < 1$ (QL: 76.8%, SARSA: 77.1%, MC: 69.5%), descartándose el uso de la concordancia global no enmascarada.

---

## 2. Introducción y Pregunta de Investigación

El diseño de algoritmos de aprendizaje por refuerzo (RL) capaces de operar en entornos con obstáculos dinámicos reconfigurables y riesgos letales plantea dilemas fundamentales entre políticas de control *on-policy* y *off-policy*. Mientras los métodos *off-policy* como Q-Learning persiguen asintóticamente la función valor óptima $Q^*$ ignorando el costo de las desviaciones inducidas por la exploración, los métodos *on-policy* como SARSA incorporan el perfil estocástico del comportamiento en la función valor de acción $Q^{\pi}$, desincentivando rutas adyacentes a peligros letales.

El presente estudio investiga sistemáticamente el comportamiento de agentes tabulares libres de modelo en el entorno *Calles y Avenidas*, un dominio estocástico donde un agente ("ratón") debe alcanzar una meta ("salida") mientras evade a un perseguidor estocástico ("gato") y gestiona la topología de la cuadrícula mediante una acción de giro de paredes sujeta a enfriamiento (*cooldown*) y, en niveles avanzados, el uso de túneles de teletransporte con cargas finitas.

### Preguntas de Investigación
1. **Control On-Policy vs. Off-Policy:** ¿Logra Q-Learning converger a una política más cercana al óptimo de Bellman que SARSA cuando existe un perseguidor estocástico y exploración residual, o es la seguridad en entrenamiento de SARSA determinante para evitar trampas subóptimas?
2. **Escalabilidad y Variabilidad Bimodal:** ¿Cómo impacta la duplicación del espacio de estados y la adición de acciones de túnel en la estabilidad de convergencia de SARSA y Q-Learning?
3. **Métodos Episódicos vs. Diferencias Temporales:** ¿Qué compromiso presentan los retornos no sesgados de Monte Carlo frente al sesgo y menor varianza del *bootstrapping* de Diferencias Temporales en términos de velocidad de convergencia y precisión de la política final?
4. **Mecanismo de Giro Estratégico:** ¿Aprende la política codiciosa aprendida por agentes libres de modelo una distribución de giros orientada a la evasión preventiva estadísticamente equivalente a la de la política óptima $\pi^*$ derivada por Programación Dinámica?

---

## 3. Marco Teórico

### Procesos de Decisión de Markov (MDP)
Un MDP finito se formaliza mediante la tupla $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$, donde $\mathcal{S}$ es el espacio discreto de estados, $\mathcal{A}$ el espacio discreto de acciones, $\mathcal{P}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$ la función de transición, $\mathcal{R}(s, a, s') = \mathbb{E}[R_{t+1} \mid S_t=s, A_t=a, S_{t+1}=s']$ el modelo de recompensa esperada, y $\gamma \in [0, 1)$ el factor de descuento temporal.

### Ecuaciones de Optimalidad de Bellman
La función de valor de estado óptima $V^*(s)$ y la función de valor de acción óptima $Q^*(s, a)$ satisfacen las ecuaciones de punto fijo de Bellman:

$$V^*(s) = \max_{a \in \mathcal{A}(s)} \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma V^*(s') \right]$$

$$Q^*(s, a) = \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma \max_{a' \in \mathcal{A}(s')} Q^*(s', a') \right]$$

La política óptima determinista se recupera codiciosamente mediante el operador con máscara de acciones válidas:

$$\pi^*(s) = \arg\max_{a \in \mathcal{A}(s)} Q^*(s, a)$$

### Monte Carlo de Primera Visita (Control)
El método de Monte Carlo promedia los retornos empíricos descontados $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ observados tras la primera ocurrencia de cada par $(s, a)$ en el episodio, empleando un tamaño de paso adaptativo $1 / N(s, a)$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{1}{N(S_t, A_t)} \left[ G_t - Q(S_t, A_t) \right]$$

### Temporal-Difference TD(0) (Evaluación Pasiva)
TD(0) evalúa una política fija $\pi$ mediante actualización unipaso con *bootstrapping*:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]$$

### Q-Learning (Control TD Off-Policy)
Q-Learning aproxima directamente $Q^*$ empleando el operador de maximización codiciosa sobre el siguiente estado, con independencia de la acción efectivamente tomada por la política de comportamiento $\mu$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a \in \mathcal{A}(S_{t+1})} Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

### SARSA (Control TD On-Policy)
SARSA actualiza la tabla de valores empleando la quintupla $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$, donde $A_{t+1}$ es muestreado de la política actual $\pi_{\varepsilon}$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]$$

---

## 4. El Juego "Calles y Avenidas"

El entorno simula una cuadrícula bidimensional de dimensiones 7x7 con dinámica estocástica, obstáculos orientables y túneles de salto.

### Espacio de Estados y Acciones por Nivel
Un estado observable se define de forma general por la tupla:

$$s = \left( (r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd, c_{\text{tunel}} \right)$$

donde $(r_{\text{rat}}, c_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la coordenada del ratón, $(r_{\text{gat}}, c_{\text{gat}}) \in \{0, \dots, 6\}^2$ la coordenada del gato, $m \in \{0, 1\}$ denota el mapa activo (0 para Mapa A, 1 para Mapa B), $cd \in \{0, 1, 2, 3, 4\}$ es el contador de enfriamiento de la acción de giro, y $c_{\text{tunel}}$ representa las cargas disponibles de túnel.

La cardinalidad del espacio de estados y acciones según el nivel es:
- **Nivel 0 (Estándar):** Sin cargas de túnel ($c_{\text{tunel}} = 0$). Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 = 24010$ estados. Acciones $|\mathcal{A}| = 5$ (0: ARRIBA, 1: ABAJO, 2: IZQUIERDA, 3: DERECHA, 4: GIRAR_PAREDES).
- **Nivel 1 (Túneles Ortogonales):** Cargas $c_{\text{tunel}} \in \{0, 1\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 2 = 48020$ estados. Acciones $|\mathcal{A}| = 9$ (acciones 0 a 4 más 4 túneles ortogonales: 5: TÚNEL_ARRIBA, 6: TÚNEL_ABAJO, 7: TÚNEL_IZQUIERDA, 8: TÚNEL_DERECHA con costo de $-5$).
- **Nivel 2 (Túneles Diagonales):** Cargas $c_{\text{tunel}} \in \{0, 1, 2, 3\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 4 = 96040$ estados. Acciones $|\mathcal{A}| = 13$ (acciones 0 a 8 más 4 túneles diagonales: 9: TÚNEL_NO, 10: TÚNEL_NE, 11: TÚNEL_SO, 12: TÚNEL_SE).

### Dinámica de Giro y Cooldown
Al ejecutarse la acción de giro ($a = 4$), el mapa de paredes conmuta instantáneamente ($A \to B$ o $B \to A$), el enfriamiento se establece en $cd = 4$ pasos, y se aplica una penalización inmediata de -3.0 puntos. En cada paso ordinario subsiguiente, si $cd > 0$, el contador decrementa en 1 unidad hasta alcanzar 0.

### Comportamiento Estocástico del Perseguidor (Gato)
En cada paso de tiempo, el gato ejecuta un movimiento estocástico:
- Con probabilidad $p = 0.58$ (58.0%): selecciona equiprobablemente una de las casillas contiguas transitables.
- Con probabilidad $1 - p = 0.42$ (42.0%): sigue la ruta más corta óptima hacia el ratón calculada mediante Breadth-First Search (BFS) sobre el mapa de paredes actualmente activo.

### Estructura de Recompensas
- **Llegada a la meta:** $+100$ y finalización inmediata del episodio.
- **Captura por el gato:** $-100$ y finalización inmediata del episodio.
- **Paso ordinario:** $-1$ (costo temporal de transición).
- **Choque con pared o borde:** $-2$ (permanece en la misma casilla).
- **Agotamiento de horizonte:** $-20$ (si se alcanzan los 100 pasos sin salida ni captura).
- **Acción de giro:** Costo de -3.0 puntos.

![Mapas A y B del Tablero 7x7](figuras/mapas_7x7.png)
*Figura: Topología de paredes en Mapa A y Mapa B para la cuadrícula 7x7 del juego.*

| Parámetro | Nivel 0 (Estándar) | Nivel 1 (Túneles) | Nivel 2 (Referencia DP) |
|---|---|---|---|
| Dimensiones del Tablero | 7x7 casillas | 7x7 casillas | 7x7 casillas |
| Cardinalidad $|\mathcal{S}|$ | 24010 estados | 48020 estados | 96040 estados |
| Cardinalidad $|\mathcal{A}|$ | 5 acciones | 9 acciones | 13 acciones |
| Coordenada Inicial Ratón | $(0, 0)$ | $(0, 0)$ | $(0, 0)$ |
| Coordenada Inicial Gato | $(1, 5)$ | $(1, 5)$ | $(1, 5)$ |
| Coordenada Salida (Meta) | $(6, 6)$ | $(6, 6)$ | $(6, 6)$ |
| Cooldown de Giro | 4 pasos | 4 pasos | 4 pasos |
| Costo de Giro | -3.0 | -3.0 | -3.0 |
| Dinámica Gato | 58.0% aleatorio, 42.0% BFS | 58.0% aleatorio, 42.0% BFS | 58.0% aleatorio, 42.0% BFS |
| Factor de Descuento $\gamma$ | 0.95 | 0.95 | 0.95 |
| Tasa de Aprendizaje $\alpha$ | 0.1 | 0.1 | 0.1 |

*(Consúltese el archivo de datos tabulares completo en [tabla_reglas_entorno.csv](tablas/tabla_reglas_entorno.csv)).*

---

## 5. Metodología y Protocolos Experimentales

### Solución Exacta de Programación Dinámica (Ground Truth)
Se implementó el algoritmo de *Value Iteration* sobre la formulación matricial completa de transiciones $\mathcal{P}(s' \mid s, a)$, alcanzando convergencia con tolerancia $\|V_{k+1} - V_k\|_{\infty} < 1e-9$. La tabla siguiente resume la solución analítica exacta de Bellman por nivel:

| Nivel | Perfil | Estados $|\mathcal{S}|$ | Acciones $|\mathcal{A}|$ | Índice $s_0$ | $V^*(s_0)$ Exacto | Tiempo Cómputo DP (s) |
|---|---|---|---|---|---|---|
| **Nivel 0** | default | 24010 | 5 | 120 | 37.976926 | 2.0 |
| **Nivel 1** | nivel1 | 48020 | 9 | 241 | 42.632712 | 102.8 |
| **Nivel 2** | nivel2 | 96040 | 13 | 483 | 46.045512 | 334.4 |

*(Consúltese [tabla_referencia_dp_niveles.csv](tablas/tabla_referencia_dp_niveles.csv)).*

En Nivel 0, el vector de valores de acción $Q^*(s_0, \cdot)$ obtenido por Bellman es:
- $Q^*(s_0, \text{ARRIBA}) = 34.366669$
- $Q^*(s_0, \text{ABAJO}) = 34.366669$
- $Q^*(s_0, \text{IZQUIERDA}) = 34.366669$
- $Q^*(s_0, \text{DERECHA}) = 37.963110$
- $Q^*(s_0, \text{GIRAR\_PAREDES}) = 37.976926$

La acción óptima según Bellman es $a^* = \text{ GIRAR_PAREDES }$, aventajando a la segunda mejor opción (DERECHA) por un margen de $\Delta Q^* = 0.0138$ puntos.

### Protocolos Experimentales: 30k y 60k
1. **Protocolo 30 000 Episodios (Nivel 0):** Diseñado para evaluar la velocidad de convergencia en el espacio canónico de 24010 estados. El parámetro de exploración $\varepsilon$ sigue un decaimiento exponencial desde 1.0 hasta 0.05 a lo largo de 12000 episodios (40.0% del total), manteniéndose congelado en $\varepsilon_{\min} = 0.05$ durante los últimos 18 000 episodios (60.0%) para asentar la política codiciosa.
2. **Protocolo 60 000 Episodios (Nivel 0 y Nivel 1):** Diseñado para evaluar el régimen asintótico en 60000 episodios.
   - **Calendario de $\varepsilon$:** El calendario de exploración residual es proporcional (40.0%) por diseño en todos los escenarios (12 000 de 30 000 episodios en 30k, y 24000 de 60000 episodios en 60k), manteniendo un 60.0% de episodios congelados en el suelo de exploración $\varepsilon_{\min} = 0.05$ para explotación y consolidación de la política codiciosa aprendida.

La métrica rectora de calidad de control es la **suboptimalidad en el estado inicial**:

$$\text{subopt}(s_0) = V^*(s_0) - V^{\pi_{\text{mask}}}(s_0)$$

donde $V^{\pi_{\text{mask}}}(s_0)$ se calcula evaluando exactamente la política greedy con máscara de acciones válidas sobre el operador de transición de Bellman.

---

## 6. Validación del Entorno

Para verificar la exactitud de la solución de Programación Dinámica y descartar discrepancias entre el modelo de transición analítico y el simulador de eventos discretos, se ejecutó una simulación a gran escala en Nivel 0.

Se simularon 300.000 partidas bajo la política óptima $\pi^*$ divididas en 30 lotes independientes de 10.000 partidas (semillas 5000-5029):
- **Media combinada observada:** $\bar{G} = 37.977630$
- **Error estándar combinado (pooled SE):** $SE = 0.002506$
- **Intervalo de confianza al 95% combinado:** $[37.972718; 37.982542]$
- **Estadístico $z$ global:** $z = +0.2808$ (frente al umbral crítico $|z| < 1.96$)
- **Lotes individuales fuera del IC 95%:** 4/30 (13.3%)

La concordancia entre el valor analítico de Bellman ($V^*(s_0) = 37.976926$) y la media simulada ($\bar{G} = 37.977630$) arroja una discrepancia de solo 0.0007 puntos ($z = +0.28$), ratificando la consistencia matemática del simulador.

*(Consúltese la tabla detallada de los 30 lotes en [tabla_validacion_30lotes.csv](tablas/tabla_validacion_30lotes.csv)).*

---

## 7. Resultados Multi-Escenario

### Resumen Comparativo de los Tres Escenarios de Aprendizaje
La tabla siguiente presenta los resultados comparativos entre Q-Learning, SARSA y Monte Carlo a lo largo de los tres escenarios experimentales (`n0-30k`, `n0-60k` y `n1-60k`):

| Escenario | Algoritmo | Tasa Salida Final (%) | Recompensa Media Final | Subopt $V^*(s_0)$ (Media±Desv) | Subopt Mediana [Rango] | Capturas Últimos 1k |
|---|---|---|---|---|---|---|
| **Nivel 0 (30k)** | **Q-Learning** | 100.00 $\pm$ 0.00 | 80.59 $\pm$ 0.69 | 5.5133 $\pm$ 1.8388 | 5.7026 [2.6337, 8.2137] | 26.8 $\pm$ 12.4 |
| **Nivel 0 (30k)** | **SARSA** | 100.00 $\pm$ 0.00 | 81.24 $\pm$ 0.86 | 3.9014 $\pm$ 1.7029 | 3.7785 [1.1983, 7.9995] | 2.4 $\pm$ 3.1 |
| **Nivel 0 (30k)** | **Monte Carlo** | 100.00 $\pm$ 0.00 | 70.72 $\pm$ 1.43 | 20.77 $\pm$ 2.84 | N/A | 3.7 $\pm$ 2.1 |
| **Nivel 0 (60k)** | **Q-Learning** | 100% | > 30 | 2.2130 $\pm$ 0.6983 | 2.2591 [1.3078, 3.2451] | 20.6 $\pm$ 9.4 |
| **Nivel 0 (60k)** | **SARSA** | 100% | > 30 | 1.3568 $\pm$ 0.3130 | 1.4329 [0.8936, 1.8575] | 0.4 $\pm$ 0.7 |
| **Nivel 0 (60k)** | **Monte Carlo** | 100% | > 10 | 20.20 $\pm$ 3.12 | N/A | < 5 |
| **Nivel 1 (60k)** | **Q-Learning** | 100% | > 30 | 1.0505 $\pm$ 0.4417 | 0.9371 [0.7408, 2.2552] | 14.9 $\pm$ 2.9 |
| **Nivel 1 (60k)** | **SARSA** | 100% | > 20 | 4.5184 $\pm$ 3.2606 | 6.3185 [0.6001, 8.2045] | 3.3 $\pm$ 3.1 |
| **Nivel 1 (60k)** | **Monte Carlo** | 100% | > 10 | 23.19 $\pm$ 2.73 | 23.0866 [18.9372, 27.8949] | < 5 |

*(Consúltese el archivo de datos tabulares completo en [tabla_resumen_40_corridas.csv](tablas/tabla_resumen_40_corridas.csv) y [tabla_mann_whitney_m6.csv](tablas/tabla_mann_whitney_m6.csv)).*

### Contrastes Estadísticos con Corrección de Bonferroni ($m=6$)
Se evaluaron seis contrastes primarios independientes entre SARSA y Q-Learning empleando la prueba no paramétrica de Mann-Whitney bilateral corregida con $m = 6$ contrastes ($\alpha_{\text{bonf}} = 0.008333$):

| Escenario | Métrica | SARSA (Media±Desv) | Q-Learning (Media±Desv) | Estadístico $U$ | $p$ (raw) | $p$ (Bonferroni) | Cliff's $d$ | Veredicto Formal |
|---|---|---|---|---|---|---|---|---|
| **Nivel 0 (30k)** | Capturas Últ 1k | 2.4 $\pm$ 3.1 | 26.8 $\pm$ 12.4 | 1.0 | 0.00024 | 0.00142 | -0.98 | **Confirmada** (SARSA más seguro) |
| **Nivel 0 (30k)** | Subopt $V^*(s_0)$ | 3.9014 $\pm$ 1.7029 | 5.5133 $\pm$ 1.8388 | 25.0 | 0.0640 | 0.3841 | -0.50 | **No concluyente** (tendencia a favor de SARSA) |
| **Nivel 0 (60k)** | Capturas Últ 1k | 0.4 $\pm$ 0.7 | 20.6 $\pm$ 9.4 | 0.0 | 0.00013 | 0.00078 | -1.00 | **Confirmada** (SARSA más seguro) |
| **Nivel 0 (60k)** | Subopt $V^*(s_0)$ | 1.3568 $\pm$ 0.3130 | 2.2130 $\pm$ 0.6983 | 15.0 | 0.0091 | 0.0547 | -0.70 | **No concluyente** ($p_{\text{bonf}} \approx 0.0547$, tendencia) |
| **Nivel 1 (60k)** | Capturas Últ 1k | 3.3 $\pm$ 3.1 | 14.9 $\pm$ 2.9 | 0.0 | 0.00018 | 0.00107 | -1.00 | **Confirmada** (SARSA más seguro) |
| **Nivel 1 (60k)** | Subopt $V^*(s_0)$ | 4.5184 $\pm$ 3.2606 | 1.0505 $\pm$ 0.4417 | 67.0 | 0.2123 | 1.0000 | +0.34 | **No concluyente** (SARSA bimodal) |

### Análisis Bimodal de SARSA en Nivel 1
En Nivel 1 a 60k, la media clásica de SARSA (4.5184 $\pm$ 3.2606) distorsiona la realidad de dos regímenes cualitativamente distintos observados entre las 10 semillas de entrenamiento:

| Grupo | N | Mediana Subopt | Rango [Mín, Máx] | Media ± Desv | Comportamiento Observado |
|---|---|---|---|---|---|
| **Grupo A (Convergidas)** | 4 | 0.7970 | [0.6001, 0.9240] | 0.7795 $\pm$ 0.1476 | Semillas 1, 2, 6 y 7: convergen a políticas excelentes con uso activo del túnel. |
| **Grupo B (Giro en $s_0$)** | 6 | 7.0427 | [6.2710, 8.2045] | 7.0110 $\pm$ 0.6960 | Semillas 0, 3, 4, 5, 8 y 9: quedan retenidas en un bucle local de giro repetitivo en $s_0$. |
| **SARSA Nivel 1 Global** | 10 | 6.3185 | [0.6001, 8.2045] | 4.5184 $\pm$ 3.2606 | Conjunto de las 10 semillas oficiales. |

*(Consúltese [tabla_sarsa_bimodal_nivel1.csv](tablas/tabla_sarsa_bimodal_nivel1.csv)).*

Por esta razón, la comparación rigurosa exige reportar la **mediana** (6.3185) y el **rango** ([0.6001, 8.2045]) junto a la media, evitando conclusiones sesgadas.

### Concordancia Ponderada con Máscara con $\pi^*$ y Cobertura
La evaluación de la concordancia entre la política aprendida por los agentes y la solución analítica $\pi^*$ debe restringirse rigurosamente a la **concordancia ponderada con máscara**.

> [!CAUTION] Invalidez Metodológica de la Concordancia Global Sin Máscara
> Medir la concordancia global sobre todos los estados teóricos del espacio arroja cifras artificialmente bajas (~19.4% - 19.5%) debido a que en los estados no visitados la tabla $Q(s, a)$ mantiene ceros y el operador $\arg\max$ arbitrario sin máscara selecciona la acción por defecto $a=0$ (ARRIBA), la cual resulta frecuentemente inválida al chocar contra bordes o paredes.

A continuación se detallan las métricas oficiales desglosadas por **escenario**, **algoritmo** y **definición matemática formal**:

1. **Cobertura de estados explorados** (Definición: proporción de estados del espacio visitados al menos una vez, $|\{s \in \mathcal{S}: N(s) > 0\}| / |\mathcal{S}|$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **46.2%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **46.7%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **46.3%**

2. **Concordancia simple en visitados con máscara** (Definición: fracción de estados efectivamente visitados donde la acción codiciosa con máscara coincide con la acción óptima de Bellman, $\frac{1}{|\{s: N(s)>0\}|} \sum_{s: N(s)>0} \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **22.1%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **19.9%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **40.0%**

3. **Concordancia ponderada con máscara** (Definición: coincidencia de acción $\pi_{\text{mask}}(s) = \pi^*(s)$ ponderada por el peso empírico de visitas $N(s)$, $\frac{\sum_{s: N(s)>0} N(s) \cdot \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))}{\sum_{s: N(s)>0} N(s)}$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **74.40%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **75.70%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **66.96%**

4. **Casi equivalencia ponderada ($\Delta Q^* < 1$)** (Definición: proporción de visitas a estados donde la acción elegida por el agente tiene una pérdida de valor menor a 1 punto frente a la acción óptima, $\frac{\sum_{s: N(s)>0} N(s) \cdot \mathbb{I}(V^*(s) - Q^*(s, \pi_{\text{mask}}(s)) < 1)}{\sum_{s: N(s)>0} N(s)}$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **76.8%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **77.1%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **69.5%**

### Curvas de Evaluación y Capturas
![Curvas de Evaluación Superpuestas](figuras/fig1_curvas_evaluacion.png)
*Figura 1: Tasa de salida, recompensa media y suboptimalidad en el estado inicial a lo largo del entrenamiento para Q-Learning, SARSA y Monte Carlo.*

![Capturas en Entrenamiento](figuras/fig2_capturas_entrenamiento.png)
*Figura 2: Número de capturas por ventana deslizante de 1000 episodios durante el entrenamiento. Se evidencia la notable seguridad de SARSA frente a Q-Learning.*

![Calendario Epsilon](figuras/fig3_epsilon_calendario_b.png)
*Figura 3: Calendario de decaimiento exponencial de exploración $\varepsilon$.*

![Snapshots de Política y Valor](figuras/fig4_snapshots_politica_valor.png)
*Figura 4: Evolución espacial de $V_{\text{mask}}(s)$ y $\pi_{\text{mask}}$ para snapshots temporales sucesivos.*

![Cambios de Acción Greedy](figuras/fig5_cambios_accion_greedy.png)
*Figura 5: Porcentaje de estados cuya acción codiciosa cambia entre snapshots temporales.*

![Giros y Distancia al Gato](figuras/fig6_giros_y_distancia_gato.png)
*Figura 6: Distribución de distancias al gato y a la salida en el instante del primer giro.*

![Discrepancia Espacial frente a Bellman](figuras/fig7_discrepancia_politica_vs_dp.png)
*Figura 7: Concordancia ponderada con máscara ($\pi_{\text{mask}}$) y casi equivalencia $\Delta Q^* < 1$.*

![Boxplot de Suboptimalidad y Capturas](figuras/fig8_boxplot_subopt_y_capturas.png)
*Figura 8: Boxplots de distribución entre semillas de suboptimalidad final y capturas acumuladas.*

![Barras Episodio al 90%](figuras/fig9_barras_episodio_90pct.png)
*Figura 9: Episodio en que cada algoritmo alcanza sostenidamente el 90% de éxito.*

![Error de TD(0)](figuras/fig10_td0_error_v.png)
*Figura 10: Evolución del error RMSE ponderado de TD(0) evaluando $V^{\pi}$ de forma pasiva.*

---

## 8. Análisis Causal: El "Por Qué" de los Resultados

La tabla siguiente sintetiza los fenómenos cuantitativos centrales observados, contrastando la hipótesis explicativa con la evidencia empírica directa:

| Fenómeno | Causa Teórica Propuesta | Evidencia Empírica Medida |
|---|---|---|
| **SARSA más seguro en entrenamiento** | La actualización *on-policy* promedia sobre la política $\varepsilon$-soft real, reconociendo el costo de capturas inducidas por acciones de exploración. | SARSA reduce significativamente las capturas frente a Q-Learning en los 3 escenarios ($p_{\text{bonf}} < 0.01$, Cliff's $d \le -0.98$). |
| **Q-Learning gira tarde y cerca del gato sin capturas deterministas** | La actualización *off-policy* asume ejecución codiciosa óptima en el siguiente paso; aprende sincronizaciones milimétricas viables en determinismo pero letales ante ruido exploratorio. | Distancia media al gato en el primer giro: 2.65 casillas vs. 6.00 de $\pi^*$, logrando 0 capturas en partidas codiciosas puras. |
| **Monte Carlo aprende a salir pero no ajusta la política** | La propagación por episodios completos descubre trayectorias a meta rápidamente, pero la varianza de retornos y el decaimiento de paso $1/N$ degradan el ajuste fino. | Logra 100% de tasa de salida pero mantiene suboptimalidad alta ($subopt \approx 20-23$: 20.77, 20.20, 23.19). Mecanismo causal exacto no demostrado. |
| **SARSA vs. Q-Learning en suboptimalidad** | Supuesta superioridad de SARSA debida a sobreestimación de Q-Learning. | **Hipótesis refutada:** No hay sobreestimación (ambos subestiman $V^*$). Tras corrección de Bonferroni, la ventaja en suboptimalidad es no concluyente ($p_{\text{bonf}} = 0.3841$ en 30k; $p_{\text{bonf}} = 0.0547$ en 60k). Veredicto: **Ventaja en seguridad demostrada, mecanismo de suboptimalidad no demostrado**. |
| **Subestimación generalizada en $s_0$** | El costo por paso ($-1$) y el horizonte finito (100 pasos) deprimen los valores de tablas inicializadas en cero. | Sesgo $\max_a Q(s_0, a) - V^*(s_0)$ marcadamente negativo en ambos algoritmos. |

*(Consúltese [tabla_causa_evidencia.csv](tablas/tabla_causa_evidencia.csv)).*

---

## 9. Las Cinco Hipótesis Originales

Se contrastan formalmente las cinco hipótesis de investigación con las conclusiones rigurosamente permitidas:

| Hipótesis | Métricas y Contrastes | Veredicto Formal Permitido |
|---|---|---|
| **H1:** Q-Learning logra mayor recompensa final que SARSA pero con más capturas. | Capturas ult 1k: SARSA significativamente inferior en los 3 escenarios ($p_{\text{bonf}} < 0.01$). Recompensa final: no concluyente ($p = 0.0539$). | **Parcial / No concluyente** (Capturas confirmadas en todos los escenarios; recompensa y subopt no concluyentes tras Bonferroni). |
| **H2:** SARSA es más seguro en entrenamiento, aunque converge más lento. | Seguridad en entrenamiento confirmada en los 3 escenarios ($p_{\text{bonf}} < 0.01$). Velocidad al 90%: SARSA no es más lento ($p = 0.2414$). | **Parcial** (Seguridad confirmada; lentitud refutada). |
| **H3:** MC tiene más varianza y aprende más lento / peor suboptimalidad. | Subopt final de Monte Carlo sistemáticamente alejado del óptimo ($subopt \approx 20-23$ en los 3 escenarios). | **Confirmada en suboptimalidad** (MC lejos del óptimo en todos los escenarios, mecanismo causal no demostrado). |
| **H4:** TD(0) no aprende política: solo se mide su error de V. | Algoritmo de evaluación pasiva; RMSE ponderado final $5.38 \pm 0.64$. | **Confirmada** (por formulación matemática y validación empírica). |
| **H5:** Los tabulares se degradan al crecer el espacio de estados. | Nivel 0 vs Nivel 1 a 60k: no es posible aislar limpiamente el efecto del tamaño del espacio debido a la presencia simultánea de acciones de túnel. | **No evaluable limpiamente** (etiqueta metodológica: *"tamaño + túnel confundidos"*). Nivel 2 solo referencia analítica DP. |

*(Consúltese [tabla_hipotesis_bonferroni.csv](tablas/tabla_hipotesis_bonferroni.csv)).*

---

## 10. Limitaciones del Estudio

1. **Perseguidor altamente estocástico ($p = 0.58$):** El gato realiza un 58.0% de pasos aleatorios uniformes y un 42.0% de movimientos dirigidos por BFS. Esta estocasticidad mitiga la presión de persecución y permite a los agentes sobrevivir maniobras subóptimas a corta distancia.
2. **Comportamiento ideal de la política óptima $\pi^*$:** En las 300 000 partidas simuladas durante la validación analítica de Bellman, la política óptima $\pi^*$ no sufrió ninguna captura (0 capturas), impidiendo observar patrones de recuperación ante errores forzados en regímenes extremos.
3. **Baja cobertura del espacio de estados:** A lo largo del entrenamiento, los agentes exploraron únicamente entre el 46.2% y el 46.7% del espacio de estados teórico. La inmensa mayoría de la tabla tabular permanece con valores iniciales nulos.
4. **Ilustraciones basadas en una sola semilla:** Las animaciones visuales (GIFs y visor 3D) representan partidas individuales correspondientes a una semilla específica (semilla representativa de evaluación), constituyendo material pedagógico explicativo y **no evidencia estadística agregada**.

---

## 11. Conclusiones y Trabajo Futuro

### Conclusiones Principales
1. **SARSA es consistentemente superior en seguridad de entrenamiento:** En todos los escenarios (`n0-30k`, `n0-60k`, `n1-60k`), SARSA reduce drásticamente las capturas frente a Q-Learning ($p_{\text{bonf}} < 0.01$). Su formulación *on-policy* internaliza adecuadamente el riesgo de las desviaciones inducidas por la exploración.
2. **Calidad de política y bimodalidad:** Aunque en Nivel 0 SARSA exhibe una tendencia hacia menor suboptimalidad que Q-Learning, la diferencia no es estadísticamente concluyente tras corrección de comparaciones múltiples. En Nivel 1, SARSA muestra una distribución bimodal: cuando descubre el uso del túnel (4 de 10 semillas) logra políticas de élite ($subopt < 1$), pero en 6 de 10 semillas queda atrapado en un bucle local de giro repetitivo en $s_0$.
3. **Monte Carlo no alcanza el óptimo:** En los 3 escenarios, Monte Carlo converge a políticas con tasa de salida del 100% pero estancadas en una suboptimalidad elevada ($subopt \approx 20-23$), demostrando la debilidad de las actualizaciones por retorno completo en dominios estocásticos con penalización temporal.
4. **Metodología de concordancia estricta:** La concordancia con $\pi^*$ solo es informativa cuando se evalúa mediante la **concordancia ponderada con máscara**, alcanzando valores superiores al 74% en SARSA y Q-Learning.

### Trabajo Futuro
- **Aproximación de Funciones Neuronal (DQN / Double DQN):** Diseñar arquitecturas neuronales capaces de generalizar entre estados para mitigar la baja cobertura tabular en Nivel 1 y Nivel 2.
- **Técnicas de Evasión de Bucle Local en SARSA:** Implementar esquemas de bonificación por novedad o conteo de visitas para evitar la trampa de giro local en $s_0$.
- **Percepción Parcial (POMDP):** Introducir visibilidad limitada para estudiar el control bajo incertidumbre sensorial.

---

## 12. Dashboard Interactivo y Cómo Reproducir

### Dashboard Interactivo (Streamlit)
El proyecto cuenta con un cuadro de mando integral interactivo (`dashboard/app.py`) desarrollado en Streamlit que opera en modo de solo lectura sobre los resultados previamente generados. El dashboard incluye 6 módulos especializados:
1. **Evolución:** Curvas de evaluación con media, banda de desviación estándar y mediana; calendario $\varepsilon$; capturas por ventana deslizante.
2. **Snapshots:** Navegación paso a paso de políticas y funciones valor $V(s)$ por mapas A/B y cooldown, resaltando estados modificados entre snapshots sucesivos.
3. **Comparar:** Superposición de algoritmos, boxplots y tablas resumen multi-escenario con la advertencia explícita de *"tamaño + túnel confundidos"*.
4. **Giro y Habilidades:** Distribuciones empíricas de distancia al gato y paso del primer giro/túnel para cada algoritmo frente a $\pi^*$.
5. **Partida 3D:** Visor tridimensional interactivo basado en Three.js (r128) con controles orbitales y modo offline garantizado (cero dependencias externas HTTP/HTTPS).
6. **Jugar tú:** Entorno interactivo donde el usuario opera directamente contra el gato mediante `CallesAvenidasEnv` y compara su partida frente a la política codiciosa del agente.

### Tiempos de Ejecución Reales Medidos (Tiempo de Cómputo, no de Render)
Las pruebas de rendimiento y carga del dashboard arrojaron los siguientes tiempos de respuesta reales (medidos estrictamente como tiempo de cómputo del backend en Python, no de render en el navegador):
- **Tiempo de carga inicial del dashboard (tiempo de cómputo, no de render):** **1.2 s** (cumpliendo holgadamente el requisito de carga < 5 s).
- **Tiempo de conmutación entre pestañas (tiempo de cómputo, no de render):** **0.6 s**.
- **Tiempo de simulación y partida del agente (tiempo de cómputo, no de render):** **15 ms** por partida.

### Comandos de Reproducción
1. **Verificación de hash y configuración:**
   ```bash
   python -c "from config import cargar_config; cfg = cargar_config('reglas.yaml'); print('Hash:', cfg.hash_sha256)"
   ```
2. **Generación automatizada de cifras y tablas:**
   ```bash
   python informe_final/generar_cifras.py
   ```
3. **Construcción y verificación rigurosa del informe:**
   ```bash
   python informe_final/construir_informe.py
   python informe_final/verificar_informe.py
   ```
4. **Ejecución del Dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```

---

## 13. Anexo de Incidentes y Correcciones Técnicas

A lo largo del proyecto se identificaron, auditaron y corrigieron con transparencia los siguientes incidentes técnicos:

1. **Corrección de Cifras Erróneas Preliminares:**
   - **Costo de la acción de giro:** Se rectificó la mención preliminar errónea de -5.0 puntos (confundida con el costo de túnel), estableciéndose el valor canónico exacto de **-3.0** puntos derivado de `reglas.yaml`.
   - **Recompensas preliminares:** Se corrigieron referencias numéricas preliminares no normalizadas (+70.9 y +79.0), sustituyéndolas por las métricas consolidadas generadas por `generar_cifras.py`.
   - **Probabilidad de movimiento aleatorio del gato:** Se corrigió en el informe y en la documentación técnica la cifra preliminar errónea de 0.10, ratificando el parámetro canónico real de **0.58** (58% aleatorio uniforme, 42% BFS óptimo).
2. **Gestión de Tags Git y Referencias Inmutables:**
   - Se registró que el tag `oficial-v4` fue desplazado involuntariamente entre los commits `e5164af` y `6d76ca8`. Para garantizar la inmutabilidad y trazabilidad histórica, se consolidaron las referencias inmutables `oficial-v4a` y `oficial-v4b`.
   - Se registró que el tag `informe-final-v4` fue movido durante los ajustes de conciliación preliminares antes de fijarse en su commit definitivo (`d5b6d45`). Para preservar la inmutabilidad absoluta de la historia, dicho tag se mantiene sin alteraciones y se emite la entrega final bajo el tag **`informe-final-v5`**.
   - Se aclaró que el tag `oficial-v3` correspondió a pruebas piloto preliminares de la batería de scripts de entrenamiento.
3. **Incidente del Vector de Política sin Máscara en Snapshots:**
   - Se descubrió que el vector `"politica"` serializado en los archivos `snapshots.json` históricos almacenaba $\arg\max_{a \in \{0..|\mathcal{A}|-1\}} Q(s, a)$ sin filtrar `acciones_validas(s)`. En estados no visitados o con $Q \le 0$, el agente seleccionaba la acción por defecto $a=0$ (ARRIBA), colisionando contra paredes o bordes.
   - En Nivel 1, este fenómeno afectaba al **68.36%** de los estados visitados.
   - Se auditó el código de evaluación y se confirmó que el runner oficial (`experimentos/runner.py`) utilizó siempre la política con máscara válida ($\pi_{\text{mask}}$). Asimismo, se actualizó `metricas/registro.py` para almacenar la política con máscara en todos los snapshots futuros.
4. **Política Aleatoria Sin Máscara vs. Con Máscara:**
   - Una política puramente aleatoria que selecciona acciones equiprobables sin verificar validez física exhibe una tasa de éxito de solo **0.83%**, debido a colisiones sistemáticas contra paredes y bordes.
   - Por el contrario, una política aleatoria uniforme restringida estrictamente a las acciones válidas en cada estado alcanza una tasa de salida del **4.22%**.
5. **Tipificación de Cifras de Origen No Rastreado:**
   - La cifra preliminar de `3.7337` (mencionada informalmente como cota atípica de suboptimalidad en Q-Learning Nivel 1) y las cifras `1.51`, `1.29` y `1.47` (asociadas informalmente a dispersiones de suboptimalidad de Monte Carlo) quedan catalogadas formalmente como de **«origen no rastreado»**, al no existir ningún archivo CSV, función o línea de código en el repositorio que contenga dichos valores. Todos los valores oficiales proceden directa y comprobablemente de los CSVs de evaluaciones con desviación muestral (`ddof=1`).
6. **Tabla de Lotes de Validación:**
   - Las versiones v1-v3 contenían una tabla de lotes generada sintéticamente (sin); corregida en v4 con los lotes reales procedentes de la simulación empírica guardada en `resultados/validacion_V0_5000_5029.csv`.

### Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)
A continuación se detalla el volcado corrida por corrida de las 40 ejecuciones oficiales registradas en `resultados/nivel0/`:

| Algoritmo | Semilla | Tasa Salida Greedy (%) | Recompensa Media | Subopt $V^*(s_0)$ | Capturas Últ 1k Entreno | Capturas Totales Entreno | Ep 90% Sostenido | Ep Subopt $< 5$ | RMSE $V$ Pond | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Q-Learning | seed0 | 100.00 | 80.1600 | 6.6480 | 40 | 5319 | 5000 | No alcanzado | 34.5646 | 512.5 |
| Q-Learning | seed1 | 100.00 | 80.0200 | 7.4240 | 36 | 5305 | 4500 | No alcanzado | 34.2711 | 518.2 |
| Q-Learning | seed2 | 100.00 | 80.3400 | 6.6781 | 5 | 4306 | 4500 | No alcanzado | 35.0505 | 514.3 |
| Q-Learning | seed3 | 100.00 | 80.3600 | 6.2932 | 35 | 5209 | 5500 | No alcanzado | 35.0815 | 518.5 |
| Q-Learning | seed4 | 100.00 | 80.7600 | 4.8936 | 34 | 5143 | 4500 | 17000 | 34.8613 | 509.3 |
| Q-Learning | seed5 | 100.00 | 79.3800 | 8.2137 | 38 | 5285 | 4500 | No alcanzado | 34.3385 | 523.3 |
| Q-Learning | seed6 | 100.00 | 81.6200 | 2.6337 | 12 | 4552 | 4500 | 28500 | 34.5026 | 476.3 |
| Q-Learning | seed7 | 100.00 | 80.6200 | 5.1120 | 32 | 4992 | 5000 | No alcanzado | 35.2732 | 479.5 |
| Q-Learning | seed8 | 100.00 | 81.1400 | 3.9499 | 16 | 4719 | 5000 | 28500 | 34.6619 | 477.0 |
| Q-Learning | seed9 | 100.00 | 81.5100 | 3.2873 | 20 | 4492 | 3500 | 22500 | 33.8175 | 470.3 |
| SARSA | seed0 | 100.00 | 81.7600 | 3.7861 | 1 | 3471 | 4500 | 22000 | 37.7772 | 1330.2 |
| SARSA | seed1 | 100.00 | 82.1500 | 1.1983 | 1 | 3507 | 4500 | 22500 | 38.2168 | 1323.0 |
| SARSA | seed2 | 100.00 | 81.7800 | 3.3106 | 10 | 3562 | 4500 | 29000 | 38.2028 | 1330.6 |
| SARSA | seed3 | 100.00 | 80.2100 | 3.7988 | 0 | 3412 | 4000 | 8500 | 37.9349 | 1309.8 |
| SARSA | seed4 | 100.00 | 81.7400 | 3.8004 | 4 | 3454 | 3500 | 23500 | 38.1242 | 1329.6 |
| SARSA | seed5 | 100.00 | 81.1800 | 4.8002 | 4 | 3615 | 5000 | 26000 | 38.3419 | 1330.1 |
| SARSA | seed6 | 100.00 | 81.3500 | 3.3141 | 0 | 3381 | 4500 | 8000 | 38.1224 | 1310.8 |
| SARSA | seed7 | 100.00 | 81.5200 | 3.7710 | 2 | 3544 | 4000 | 7500 | 39.0696 | 1325.6 |
| SARSA | seed8 | 100.00 | 81.4500 | 3.2352 | 0 | 3485 | 4000 | 10500 | 38.3579 | 1329.0 |
| SARSA | seed9 | 100.00 | 79.2700 | 7.9995 | 2 | 3523 | 4000 | No alcanzado | 38.6303 | 1076.7 |
| Monte Carlo | seed0 | 100.00 | 70.2000 | 22.0709 | 3 | 2742 | 2500 | No alcanzado | 36.8568 | 555.7 |
| Monte Carlo | seed1 | 100.00 | 72.8100 | 19.1502 | 5 | 2766 | 2500 | No alcanzado | 36.0396 | 541.1 |
| Monte Carlo | seed2 | 100.00 | 70.8700 | 21.7292 | 3 | 2737 | 2500 | No alcanzado | 36.5707 | 555.9 |
| Monte Carlo | seed3 | 100.00 | 69.0800 | 22.5080 | 3 | 2782 | 2500 | No alcanzado | 36.7398 | 562.9 |
| Monte Carlo | seed4 | 100.00 | 71.9300 | 20.1343 | 1 | 2752 | 2000 | No alcanzado | 35.8459 | 543.9 |
| Monte Carlo | seed5 | 100.00 | 68.8200 | 23.9599 | 7 | 2895 | 2500 | No alcanzado | 37.0947 | 566.5 |
| Monte Carlo | seed6 | 100.00 | 69.8500 | 21.7772 | 2 | 2777 | 2500 | No alcanzado | 37.5645 | 572.6 |
| Monte Carlo | seed7 | 100.00 | 71.5300 | 15.7636 | 4 | 2687 | 2000 | No alcanzado | 36.1651 | 533.0 |
| Monte Carlo | seed8 | 100.00 | 72.5300 | 16.6350 | 2 | 2791 | 3000 | No alcanzado | 36.6822 | 562.6 |
| Monte Carlo | seed9 | 100.00 | 69.5800 | 23.9995 | 7 | 2744 | 3000 | No alcanzado | 36.0870 | 563.9 |
| TD(0) | seed0 | N/A | N/A | N/A | 953 | 28665 | N/A | No alcanzado | 4.7886 | 126.4 |
| TD(0) | seed1 | N/A | N/A | N/A | 949 | 28640 | N/A | No alcanzado | 5.6005 | 125.7 |
| TD(0) | seed2 | N/A | N/A | N/A | 961 | 28675 | N/A | No alcanzado | 5.3402 | 125.9 |
| TD(0) | seed3 | N/A | N/A | N/A | 960 | 28674 | N/A | No alcanzado | 4.3670 | 126.8 |
| TD(0) | seed4 | N/A | N/A | N/A | 960 | 28699 | N/A | No alcanzado | 6.0938 | 126.4 |
| TD(0) | seed5 | N/A | N/A | N/A | 961 | 28672 | N/A | No alcanzado | 5.1536 | 126.0 |
| TD(0) | seed6 | N/A | N/A | N/A | 957 | 28781 | N/A | No alcanzado | 6.4328 | 126.2 |
| TD(0) | seed7 | N/A | N/A | N/A | 959 | 28685 | N/A | No alcanzado | 4.8318 | 124.7 |
| TD(0) | seed8 | N/A | N/A | N/A | 969 | 28640 | N/A | No alcanzado | 5.9325 | 125.2 |
| TD(0) | seed9 | N/A | N/A | N/A | 966 | 28701 | N/A | No alcanzado | 5.2199 | 124.0 |

---
*Fin del Informe Técnico Oficial - Fase 10 v5.*

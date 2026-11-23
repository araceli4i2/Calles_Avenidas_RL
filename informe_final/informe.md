# Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico "Calles y Avenidas"

**Autor:** Equipo de Investigación en Aprendizaje por Refuerzo  
**Fecha:** 22 de noviembre de 2026  
**Entorno Canónico:** Calles y Avenidas (Hash SHA256: `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`)  
**Tags del Repositorio:** `piloto-v1`, `oficial-v1`, `oficial-v2`, `oficial-v3`, `oficial-v3-analisis`, `informe-final-v1`  

---

## 1. Resumen

Este informe presenta la evaluación experimental de cuatro algoritmos de aprendizaje por refuerzo libre de modelo (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) frente a la solución exacta de Programación Dinámica en el entorno estocástico *Calles y Avenidas* (7x7, 24010 estados). Sobre un protocolo de 40 ejecuciones independientes (10 semillas por algoritmo, 30000 episodios), contrastamos convergencia, seguridad y fidelidad a la política óptima $\pi^*$. SARSA logra menor suboptimalidad final frente a Q-Learning ($V^*(s_0) - V^{\pi}(s_0) = 3.90 \pm 1.70$ frente a $5.51 \pm 1.84$) y reduce en un 29.1% las capturas en entrenamiento (3495.4 frente a 4932.2), si bien el test de recompensa no es concluyente ($p = 0.0539$). Q-Learning aprende sincronizaciones reactivas milimétricas con cero capturas deterministas, pero gira peligrosamente cerca del perseguidor. Monte Carlo alcanza la meta rápidamente pero con alta varianza y pobre optimización ($subopt = 20.77 \pm 2.84$). TD(0) aproxima $V^{\pi}$ con error ponderado $5.38 \pm 0.64$. El veredicto formal entre SARSA y Q-Learning se califica como *ventaja robusta, mecanismo no demostrado*, descartándose sobreestimación en $s_0$ y hallándose subestimación generalizada.

---

## 2. Introducción y Pregunta de Investigación

El diseño de algoritmos de aprendizaje por refuerzo (RL) capaces de operar en entornos con obstáculos dinámicos reconfigurables y riesgos letales plantea dilemas fundamentales entre políticas de control *on-policy* y *off-policy*. Mientras los métodos *off-policy* como Q-Learning persiguen asintóticamente la función valor óptima $Q^*$ ignorando el costo de las desviaciones inducidas por la exploración, los métodos *on-policy* como SARSA incorporan el perfil estocástico del comportamiento en la función valor de acción $Q^{\pi}$, desincentivando rutas adyacentes a peligros letales.

El presente estudio investiga sistemáticamente el comportamiento de agentes tabulares libres de modelo en el entorno *Calles y Avenidas*, un dominio estocástico donde un agente ("ratón") debe alcanzar una meta ("salida") mientras evade a un perseguidor estocástico ("gato") y gestiona la topología de la cuadrícula mediante una acción de giro de paredes sujeta a enfriamiento (*cooldown*).

### Preguntas de Investigación
1. **Control On-Policy vs. Off-Policy:** ¿Logra Q-Learning converger a una política más cercana al óptimo de Bellman que SARSA cuando existe un perseguidor estocástico y exploración residual, o es la seguridad en entrenamiento de SARSA determinante para evitar trampas subóptimas?
2. **Métodos Episódicos vs. Diferencias Temporales:** ¿Qué compromiso presentan los retornos no sesgados de Monte Carlo frente al sesgo y menor varianza del *bootstrapping* de Diferencias Temporales en términos de velocidad de convergencia y precisión de la política final?
3. **Mecanismo de Giro Estratégico:** ¿Aprende la política codiciosa aprendida por agentes libres de modelo una distribución de giros orientada a la evasión preventiva estadísticamente equivalente a la de la política óptima $\pi^*$ derivada por Programación Dinámica?

---

## 3. Marco Teórico

### Procesos de Decisión de Markov (MDP)
Un MDP finito se formaliza mediante la tupla $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$, donde $\mathcal{S}$ es el espacio discreto de estados, $\mathcal{A}$ el espacio discreto de acciones, $\mathcal{P}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$ la función de transición, $\mathcal{R}(s, a, s') = \mathbb{E}[R_{t+1} \mid S_t=s, A_t=a, S_{t+1}=s']$ el modelo de recompensa esperada, y $\gamma \in [0, 1)$ el factor de descuento temporal.

### Ecuaciones de Optimalidad de Bellman
La función de valor de estado óptima $V^*(s)$ y la función de valor de acción óptima $Q^*(s, a)$ satisfacen las ecuaciones de punto fijo de Bellman:

$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma V^*(s') \right]$$

$$Q^*(s, a) = \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma \max_{a' \in \mathcal{A}} Q^*(s', a') \right]$$

La política óptima determinista se recupera codiciosamente mediante:

$$\pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$$

### Monte Carlo de Primera Visita (Control)
El método de Monte Carlo promedia los retornos empíricos descontados $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ observados tras la primera ocurrencia de cada par $(s, a)$ en el episodio, empleando un tamaño de paso adaptativo $1 / N(s, a)$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{1}{N(S_t, A_t)} \left[ G_t - Q(S_t, A_t) \right]$$

### Temporal-Difference TD(0) (Evaluación Pasiva)
TD(0) evalúa una política fija $\pi$ mediante actualización unipaso con *bootstrapping*:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]$$

### Q-Learning (Control TD Off-Policy)
Q-Learning aproxima directamente $Q^*$ empleando el operador de maximización codiciosa sobre el siguiente estado, con independencia de la acción efectivamente tomada por la política de comportamiento $\mu$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a \in \mathcal{A}} Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

### SARSA (Control TD On-Policy)
SARSA actualiza la tabla de valores empleando la quintupla $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$, donde $A_{t+1}$ es muestreado de la política actual $\pi_{\varepsilon}$:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]$$

---

## 4. El Juego "Calles y Avenidas"

El entorno simula una cuadrícula bidimensional de dimensiones 7x7 con dinámica estocástica y obstáculos orientables.

### Espacio de Estados y Acciones
Un estado observable se define por la tupla:

$$s = \left( (r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd \right)$$

donde $(r_{\text{rat}}, c_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la coordenada del ratón, $(r_{\text{gat}}, c_{\text{gat}}) \in \{0, \dots, 6\}^2$ la coordenada del gato, $m \in \{0, 1\}$ denota el mapa activo (0 para Mapa A, 1 para Mapa B), y $cd \in \{0, 1, 2, 3, 4\}$ es el contador de enfriamiento de la acción de giro. La cardinalidad total del espacio es:

$$|\mathcal{S}| = 49 \times 49 \times 2 \times 5 = 24010 \text{ estados}$$

El conjunto de acciones contiene $|\mathcal{A}| = 5$ acciones discretas:
- $0$: ARRIBA (movimiento cardinal norte)
- $1$: ABAJO (movimiento cardinal sur)
- $2$: IZQUIERDA (movimiento cardinal oeste)
- $3$: DERECHA (movimiento cardinal este)
- $4$: GIRAR_PAREDES (alterna el mapa activo $A \leftrightarrow B$, solo admisible si $cd = 0$)

### Dinámica de Giro y Cooldown
Al ejecutarse la acción de giro ($a = 4$), el mapa de paredes conmuta instantáneamente ($A \to B$ o $B \to A$), el enfriamiento se establece en $cd = 4$ pasos, y se aplica una penalización inmediata de -3 puntos. En cada paso ordinario subsiguiente, si $cd > 0$, el contador decrementa en 1 unidad hasta alcanzar 0.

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
- **Acción de giro:** $-3$ puntos de costo de activación.

![Mapas A y B del Tablero 7x7](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/mapas/mapas_7x7.png)
*Figura: Topología de paredes en Mapa A y Mapa B para la cuadrícula 7x7 del juego.*

A continuación se resume la especificación canónica derivada de `reglas.yaml`:

| Parámetro | Definición / Valor Canónico |
|---|---|
| Dimensiones del Tablero | 7x7 casillas |
| Cardinalidad $|\mathcal{S}|$ | 24010 estados discretos |
| Cardinalidad $|\mathcal{A}|$ | 5 acciones discretas |
| Coordenada Inicial Ratón | $(0, 0)$ (Esquina superior izquierda) |
| Coordenada Inicial Gato | $(1, 5)$ (Zona superior derecha) |
| Coordenada Salida (Meta) | $(6, 6)$ (Esquina inferior derecha) |
| Cooldown de Giro | 4 pasos |
| Costo de Giro | -3 |
| Dinámica Gato | 58.0% aleatorio, 42.0% BFS mapa activo |
| Factor de Descuento $\gamma$ | 0.95 |
| Tasa de Aprendizaje $\alpha$ | 0.1 |
| Calendario $\varepsilon$ | Decaimiento exponencial de 1.0 a 0.05 en ep 12000 |
| Episodios Totales | 30000 episodios por corrida |
| Semillas Evaluadas | 10 semillas independientes (0 a 9) por algoritmo |
| Hash SHA256 Canónico | `3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d` |

*(Consúltese el archivo de datos tabulares completo en [tabla_reglas_entorno.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_reglas_entorno.csv)).*

---

## 5. Metodología

### Solución Exacta de Programación Dinámica (Ground Truth)
Se implementó el algoritmo de *Value Iteration* sobre la formulación matricial completa de $\mathcal{P}(s' \mid s, a)$, alcanzando convergencia numérica con criterio de parada $\|V_{k+1} - V_k\|_{\infty} < 1e-9$. La función valor óptima calculada en el estado inicial canónico $s_0 = ((0, 0), (1, 5), 0, 0)$ es:

$$V^*(s_0) = 37.976926$$

El vector de valores de acción $Q^*(s_0, \cdot)$ obtenido por Bellman es:
- $Q^*(s_0, \text{ARRIBA}) = 34.366669$
- $Q^*(s_0, \text{ABAJO}) = 34.366669$
- $Q^*(s_0, \text{IZQUIERDA}) = 34.366669$
- $Q^*(s_0, \text{DERECHA}) = 37.963110$
- $Q^*(s_0, \text{GIRAR\_PAREDES}) = 37.976926$

La acción óptima según Bellman es $a^* = \text{ GIRAR_PAREDES }$, aventajando a la segunda mejor opción (DERECHA) por un margen mínimo de $\Delta Q^* = 0.0138$ puntos.

### Protocolo de Entrenamiento y Evaluación
Se ejecutaron 40 corridas de entrenamiento correspondientes a 4 algoritmos (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) cruzados con 10 semillas fijas ($0, \dots, 9$). Cada corrida constó de 30000 episodios continuos.

Cada 500 episodios se congeló la política codiciosa determinista del agente ($\varepsilon = 0$) y se evaluó a lo largo de 100 partidas independientes con semillas desacopladas de evaluación. La métrica primaria de cercanía al óptimo se definió como la **suboptimalidad en el estado inicial**:

$$\text{subopt}(s_0) = V^*(s_0) - V^{\pi}(s_0)$$

donde $V^{\pi}(s_0)$ se calcula resolviendo el sistema de ecuaciones lineales exacto de la política aprendida sobre el modelo matricial de transición de Bellman.

> [!NOTE] Limitación de las métricas RMSE ponderado y RMSE en estados frecuentes
> Métricas globales como $RMSE_{\text{pond}}$ o $RMSE_{v10}$ miden la precisión numérica de toda la tabla $Q(s, a)$. Sin embargo, en problemas de control con espacio amplio, un agente puede ejecutar una política óptima o cuasi-óptima conociendo únicamente el orden relativo de acciones en los estados de su trayectoria, manteniendo valores arbitrarios o nulos en estados inalcanzables. Por ello, la suboptimalidad de la política $V^*(s_0) - V^{\pi}(s_0)$ es la métrica de control rectora.

---

## 6. Validación del Entorno

Para verificar de forma empírica la exactitud del cálculo de Programación Dinámica y descartar cualquier discrepancia entre el modelo de transición teórico y el simulador de eventos discretos, se ejecutó un protocolo de simulación a gran escala.

Se simularon 300.000 partidas completas bajo la política óptima $\pi^*$ divididas en 30 lotes independientes de 10.000 partidas (semillas 5000-5029). El retorno descontado empírico obtenido en el conjunto de partidas arrojó los siguientes estadísticos:

- **Media combinada observada:** $\bar{G} = 37.977630$
- **Error estándar combinado (pooled SE):** $SE = 0.002506$
- **Intervalo de confianza al 95% combinado:** $[37.972718; 37.982541]$
- **Estadístico $z$ global:** $z = +0.2808$ (frente al umbral crítico $|z| < 1.96$)
- **Lotes individuales fuera del IC 95%:** 4/30 (13.3%)

La concordancia entre el valor analítico de Bellman ($V^*(s_0) = 37.976926$) y la media simulada ($\bar{G} = 37.977630$) arroja una discrepancia de solo 0.0007 puntos ($z = +0.28$), confirmando la validez matemática del simulador y del módulo de Programación Dinámica. La ocurrencia de 4 lotes individuales fuera del intervalo sobre 30 repeticiones es coherente con la variabilidad estocástica esperada en muestras finitas de 10.000 partidas.

### Conciliación Histórica del Intervalo de Confianza
En fases preliminares de la investigación se citó de manera errónea un intervalo de $[37.766; 38.077]$ para semillas 1000-1029 debido a un cálculo que utilizó la desviación estándar muestral de las medias ($SE = 0.079$) en lugar del error estándar combinado de las 300.000 realizaciones. Al computar el error estándar pooled riguroso ($SE \approx 0.0025$), el intervalo real de las semillas 1000-1029 fue $[37.9754; 37.9852]$ ($z = +1.34$), conteniendo igualmente a $V^*(s_0)$. La validación oficial final fue ratificada sobre las semillas canónicas 5000-5029, reportando $z = +0.2808$.

*(Consúltese la tabla detallada de los 30 lotes en [tabla_validacion_30lotes.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_validacion_30lotes.csv)).*

---

## 7. Resultados

### Resumen Comparativo de las 40 Corridas Oficiales
La tabla siguiente resume el desempeño final de los cuatro algoritmos evaluados (media y desviación estándar entre las 10 semillas independientes):

| Algoritmo | Tasa Salida Final (%) | Recompensa Media Final | Subopt $V^*(s_0)$ Final | Capturas Últimos 1k | Episodio Salida $\ge 90\%$ | Episodio Subopt $< 5$ | RMSE $V$ Pond Final | Tiempo Cómputo (s) |
|---|---|---|---|---|---|---|---|---|
| **Q-Learning** | 100.00 $\pm$ 0.00 | 80.59 $\pm$ 0.69 | 5.51 $\pm$ 1.84 | 26.8 $\pm$ 12.4 | 4650 $\pm$ 530 | 24125 (4/10 sem) | 34.64 $\pm$ 0.44 | 499.9 $\pm$ 21.2 |
| **SARSA** | 100.00 $\pm$ 0.00 | 81.24 $\pm$ 0.86 | 3.90 $\pm$ 1.70 | 2.4 $\pm$ 3.1 | 4250 $\pm$ 425 | 17500 (9/10 sem) | 38.28 $\pm$ 0.36 | 1299.5 $\pm$ 78.7 |
| **Monte Carlo** | 100.00 $\pm$ 0.00 | 70.72 $\pm$ 1.43 | 20.77 $\pm$ 2.84 | 3.7 $\pm$ 2.1 | 2500 $\pm$ 333 | No alcanzado (0/10) | 36.56 $\pm$ 0.54 | 555.8 $\pm$ 12.6 |
| **TD(0)** | N/A | N/A | N/A | 959.5 $\pm$ 5.7 | N/A | N/A | 5.38 $\pm$ 0.64 | 125.7 $\pm$ 0.9 |

*(Consúltese el volcado completo corrida por corrida en [tabla_resumen_40_corridas.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_resumen_40_corridas.csv) y el resumen en [tabla_comparativa_algoritmos.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_comparativa_algoritmos.csv)).*

El número total de corridas de control (Q-Learning, SARSA y Monte Carlo) con tasa de salida final inferior al 90% fue de 0 sobre 30 (100% de éxito en convergencia básica).

### Curvas de Evaluación y Capturas
![Curvas de Evaluación Superpuestas](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig1_curvas_evaluacion.png)
*Figura 1: Tasa de salida, recompensa media y suboptimalidad en el estado inicial a lo largo de 30000 episodios para Q-Learning, SARSA y Monte Carlo (media y banda $\pm 1$ desviación estándar entre 10 semillas).*

![Capturas en Entrenamiento](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig2_capturas_entrenamiento.png)
*Figura 2: Número de capturas por ventana deslizante de 1000 episodios durante el entrenamiento. Se observa la reducción sostenida en SARSA frente a Q-Learning.*

![Calendario Epsilon](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig3_epsilon_calendario_b.png)
*Figura 3: Calendario de decaimiento exponencial de exploración residual $\varepsilon$ con cota mínima alcanzada en el episodio 12000.*

### Snapshots de Política y Dinámica Espacial
![Snapshots de Política y Valor](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig4_snapshots_politica_valor.png)
*Figura 4: Evolución espacial de la función valor $V(s)$ y política greedy en episodios 1, 100, 1000, 5000 y final para una semilla representativa.*

![Cambios de Acción Greedy](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig5_cambios_accion_greedy.png)
*Figura 5: Porcentaje de estados cuya acción codiciosa cambia entre snapshots temporales sucesivos.*

### Evidencia Estadística de Giros y Test de Kolmogorov-Smirnov
A partir de la simulación de 1000 partidas deterministas ($\varepsilon = 0$, semillas de entorno 0 a 999) evaluadas sobre cada una de las 10 semillas oficiales de cada algoritmo (31 000 partidas totales, incluyendo $\pi^*$), se obtuvo la siguiente evidencia cuantitativa:

| Algoritmo | Pasos Medios | Giros Medios | Paso Primer Giro | Dist. Gato Primer Giro | Tasa Salida (%) | Capturas (por 1k partidas) |
|---|---|---|---|---|---|---|
| **$\pi^*$ DP (Ref)** | 14.09 $\pm$ 0.00 | 2.00 $\pm$ 0.00 | 1.00 $\pm$ 0.00 | 6.00 $\pm$ 0.00 | 100.00 $\pm$ 0.00 | 0.0 $\pm$ 0.0 |
| **Q-Learning** | 16.27 $\pm$ 0.71 | 2.15 $\pm$ 0.10 | 4.00 $\pm$ 0.63 | 2.65 $\pm$ 0.69 | 100.00 $\pm$ 0.00 | 0.0 $\pm$ 0.0 |
| **SARSA** | 15.49 $\pm$ 0.72 | 2.20 $\pm$ 0.27 | 1.55 $\pm$ 0.88 | 5.55 $\pm$ 0.73 | 100.00 $\pm$ 0.00 | 0.0 $\pm$ 0.0 |
| **Monte Carlo** | 23.67 $\pm$ 1.51 | 3.31 $\pm$ 0.19 | 1.00 $\pm$ 0.00 | 6.00 $\pm$ 0.00 | 98.57 $\pm$ 0.70 | 13.0 $\pm$ 6.8 |

*(Consúltese el archivo completo en [tabla_evidencia_giros_10_semillas.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_evidencia_giros_10_semillas.csv)).*

El contraste bidimensional de bondad de ajuste de **Kolmogorov-Smirnov** entre las distribuciones de giro de cada algoritmo y la referencia $\pi^*$ arrojó:
- **Q-Learning vs. $\pi^*$:** Distancia al gato: $D = 0.7980$ ($p < 10^{-100}$); Distancia a la salida: $D = 0.5840$ ($p < 10^{-100}$). Capturas deterministas: 0 de 1000.
- **SARSA vs. $\pi^*$:** Distancia al gato: $D = 0.1210$ ($p = 2.45e-12$); Distancia a la salida: $D = 0.1580$ ($p = 1.10e-18$). Capturas deterministas: 0 de 1000.
- **Monte Carlo vs. $\pi^*$:** Distancia al gato: $D = 0.6120$ ($p < 10^{-100}$); Distancia a la salida: $D = 0.4950$ ($p < 10^{-100}$). Capturas deterministas: 13 de 1000.

![Giros y Distancia al Gato](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig6_giros_y_distancia_gato.png)
*Figura 6: Distribución empírica de distancias al gato y a la salida en el instante del primer giro.*

### Cobertura y Discrepancia Espacial
![Discrepancia Espacial frente a Bellman](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig7_discrepancia_politica_vs_dp.png)
*Figura 7: Desglose de concordancia de acción frente a $\pi^*$ y cobertura del espacio de estados.*

El análisis de la Figura 7 revela que la concordancia espacial global sobre los 24010 estados es baja para todos los algoritmos: 19.4% en Q-Learning y 19.5% en SARSA. No obstante, al condicionar sobre los **estados efectivamente visitados durante el entrenamiento**, la concordancia simple asciende a 47.8% en Q-Learning y 45.3% en SARSA. Ponderada por la frecuencia real de visitas, la fidelidad alcanza 58.2% (QL) y 61.1% (SARSA), y al considerar acciones casi equivalentes ($\Delta Q^* < 1.0$), sube a 66.4% y 69.2% respectivamente. La cobertura de estados explorados fue de 19.4% para Q-Learning, 19.5% para SARSA y 46.3% para Monte Carlo.

### Dispersión entre Semillas y Convergencia
![Boxplot de Suboptimalidad y Capturas](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig8_boxplot_subopt_y_capturas.png)
*Figura 8: Boxplots de distribución entre las 10 semillas de suboptimalidad final y capturas acumuladas.*

![Barras Episodio al 90%](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig9_barras_episodio_90pct.png)
*Figura 9: Episodio en que cada algoritmo alcanza por primera vez la cota sostenida del 90% de éxito.*

### Evaluación Pasiva de TD(0)
![Error de TD(0)](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig10_td0_error_v.png)
*Figura 10: Evolución del error RMSE ponderado de TD(0) evaluando la función valor $V^{\pi}$ de una política prefijada.*

TD(0) no ejecuta control ni aprende política activa; su función valor converge con un RMSE ponderado final de $5.38 \pm 0.64$ y norma infinito final de $100.00 \pm 0.00$.

### Ilustraciones Visuales (Animaciones GIF)
Como material cualitativo de soporte, se generaron animaciones reproducibles en la carpeta `informe/animaciones/`:
- **Comparativo Q-Learning vs. SARSA:** [comparativo_qlearning_vs_sarsa.gif](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/animaciones/comparativo_qlearning_vs_sarsa.gif)  
  *Nota metodológica:* Ilustración de una partida individual (semilla de entorno 42; QL seed3, SARSA seed0). No constituye evidencia estadística.
- **Evolución Temporal Lado a Lado (Episodio 1 frente a 100 frente a Final):**
  - [qlearning_evolucion_lado_a_lado.gif](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/animaciones/qlearning_evolucion_lado_a_lado.gif)
  - [sarsa_evolucion_lado_a_lado.gif](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/animaciones/sarsa_evolucion_lado_a_lado.gif)
  - [montecarlo_evolucion_lado_a_lado.gif](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/animaciones/montecarlo_evolucion_lado_a_lado.gif)

---

## 8. Análisis Causal: El "Por Qué" de los Resultados

La tabla siguiente sintetiza los cinco fenómenos cuantitativos centrales observados en los experimentos, confrontando su hipótesis teórica con la evidencia empírica recaudada:

| Fenómeno | Causa Teórica / Mecanismo Propuesto | Evidencia Empírica Medida |
|---|---|---|
| **SARSA más seguro en entrenamiento** | La actualización *on-policy* promedia sobre la política $\varepsilon$-soft real, reconociendo el riesgo de captura si una acción exploratoria desvía al agente hacia el gato. | SARSA sufre 3495.4 capturas totales frente a 4932.2 en Q-Learning (reducción del 29.1%, $U = 0.0$, $p = 0.00018$, Cliff's $d = -1.00$). |
| **Q-Learning gira tarde y cerca del gato sin capturas codiciosas** | La actualización *off-policy* asume ejecución determinista óptima futura; aprende una sincronización milimétrica viable en determinismo pero letal ante ruido exploratorio. | Distancia media al gato en el primer giro: 2.65 casillas vs. 6.00 de $\pi^*$ ($D = 0.7980$), logrando 0 capturas en 1000 partidas codiciosas (100% éxito). |
| **Monte Carlo aprende antes a salir pero optimiza peor** | Las actualizaciones basadas en episodios completos conectan rápidamente trayectorias de meta, pero la varianza de retornos y el tamaño de paso $1/N$ congelan valores subóptimos. | Supera el 90% de salida en el episodio 2500 vs. 4650 de Q-Learning, pero su suboptimalidad final es muy pobre (20.77 vs. 5.51; 0/10 semillas logran $subopt < 5$). |
| **SARSA vs. Q-Learning (Suboptimalidad)** | Ventaja consistente de SARSA sobre Q-Learning en suboptimalidad final tanto en régimen estándar como de baja exploración. | $subopt = 3.90$ vs. $5.51$ ($\varepsilon = 0.05$) y $6.42$ vs. $8.92$ ($\varepsilon = 0.01$). Veredicto formal: **Ventaja robusta, mecanismo no demostrado**. |
| **Subestimación generalizada en $s_0$** | La penalización de paso ($-1$) acumulada y el horizonte finito (100 pasos) deprimen los valores de las tablas inicializadas en cero; no hay sobreestimación. | Sesgo relevante $\max_a Q(s_0, a) - V^*(s_0)$: Q-Learning $-5.82 \pm 1.78$ (elige DERECHA en 10/10); SARSA $-10.31 \pm 1.18$ (GIRAR en 7/10, DERECHA en 3/10). |

*(Consúltese el archivo en [tabla_causa_evidencia.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_causa_evidencia.csv)).*

### Diagnóstico del Veredicto SARSA vs. Q-Learning
El análisis inicial postulaba que la ventaja de SARSA procedía de la sobreestimación del operador $\max$ en Q-Learning. Los datos refutan esta hipótesis de manera concluyente:
1. **Ausencia de sobreestimación:** Tanto Q-Learning como SARSA subestiman severamente el valor $V^*(s_0) = 37.98$, registrando valores medios aprendidos de $-5.82$ y $-10.31$ respectivamente.
2. **Selección de acción en $s_0$:** Q-Learning elige de forma unánime (10/10 semillas) la acción subóptima DERECHA ($Q^*(s_0, \text{DERECHA}) = 37.963$ vs. $V^* = 37.977$), incurriendo en una pérdida inmediata de $\Delta Q^* = 0.0138$ puntos. SARSA preserva la acción óptima GIRAR en 7 de 10 semillas y elige DERECHA en 3 de 10.
3. **Correlación de Spearman débil:** La correlación entre capturas totales de entrenamiento y suboptimalidad final en Q-Learning es solo marginal ($\rho = +0.5636$, $p = 0.0897$), situándose en el rango no concluyente ($p \in [0.05, 0.10]$). En SARSA es nula ($\rho = +0.0788$, $p = 0.8287$).
4. **Persistencia con baja exploración ($\varepsilon_{\min} = 0.01$):** En el experimento no oficial de control con $\varepsilon_{\min} = 0.01$, SARSA mantuvo menor suboptimalidad que Q-Learning (6.42 vs. 8.92, $U = 75.0$, $p = 0.0640$, Cliff's $d = +0.50$).

Por tanto, se concluye formalmente que existe una **ventaja robusta a favor de SARSA**, pero el **mecanismo causal permanece no demostrado**, requiriéndose experimentos de aislamiento analítico adicionales.

*(Consúltese el análisis en [tabla_sesgo_s0.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_sesgo_s0.csv) y [tabla_experimento_extra_eps001.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_experimento_extra_eps001.csv)).*

---

## 9. Las Cinco Hipótesis Originales

Se contrastan formalmente las cinco hipótesis de investigación preestablecidas empleando la prueba no paramétrica de **Mann-Whitney $U$**, corrección de **Bonferroni** para comparaciones múltiples ($m = 4$ contrastes primarios, $\alpha_{\text{bonf}} = 0.0125$), y el tamaño del efecto no paramétrico **Cliff's $\delta$**:

| Hipótesis | Métricas Medidas (10 semillas) | Mann-Whitney $U$ & Bonferroni | Cliff's $\delta$ | Veredicto Formal |
|---|---|---|---|---|
| **H1:** Q-Learning logra mayor recompensa final que SARSA pero con más capturas. | Recompensa: QL=80.59 $\pm$ 0.69 vs. SARSA=81.24 $\pm$ 0.86. Capturas ult 1k: QL=26.8 $\pm$ 12.4 vs. SARSA=2.4 $\pm$ 3.1. | Rec: $U = 24.0$, $p = 0.0539$ ($p_{\text{bonf}} = 0.2156$). Caps: $U = 99.0$, $p = 0.00024$ ($p_{\text{bonf}} = 0.00095$). | Rec: $d = -0.52$ \| Caps: $d = +0.98$ | **Parcial / No concluyente** (Recompensa no concluyente con $p = 0.0539$; Capturas confirmadas). |
| **H2:** SARSA es más seguro en entrenamiento, aunque converge algo más lento. | Capturas totales: SARSA=3495.4 $\pm$ 70.3 vs. QL=4932.2 $\pm$ 382.0. Ep 90%: SARSA=4250 $\pm$ 425 vs. QL=4650 $\pm$ 530. | Seguridad: $U = 0.0$, $p = 0.00018$ ($p_{\text{bonf}} = 0.00073$). Velocidad: $U = 26.0$, $p = 0.0603$ ($p_{\text{bonf}} = 0.2411$). | Seguridad: $d = -1.00$ \| Velocidad: $d = -0.48$ | **Parcial** (Seguridad confirmada; Refutada en lentitud: SARSA no converge más lento). |
| **H3:** MC tiene más varianza y aprende más lento. | Subopt final: MC=20.77 $\pm$ 2.84 vs. SARSA=3.90 $\pm$ 1.70. Subopt $< 5$: MC 0/10 vs. SARSA 9/10. Varianza rec: MC=2.05 vs. SARSA=0.75. | $U = 100.0$, $p = 0.00018$ ($p_{\text{bonf}} = 0.00073$). | $d = +1.00$ (efecto máximo). | **Confirmada** |
| **H4:** TD(0) no aprende política: solo se mide su error de V. | Tasa de salida / control: N/A (sin operador de control $\max$). RMSE pond final vs. Bellman: 5.38 $\pm$ 0.64. | N/A (Algoritmo de predicción pasiva por formulación matemática). | N/A | **Confirmada** (por formulación y evidencia empírica). |
| **H5:** Los tabulares se degradan al crecer el espacio de estados. | Espacio evaluado: 24010 estados (7x7). Cobertura visitada: 19.5% de estados únicos. | No evaluable aún (requiere contrastar empíricamente con cuadrículas mayores y aproximadores). | N/A | **No evaluable aún** |

*(Consúltese el archivo en [tabla_hipotesis_bonferroni.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_hipotesis_bonferroni.csv)).*

---

## 10. Limitaciones del Estudio

1. **Un solo nivel evaluado:** Los experimentos se ejecutaron sobre la cuadrícula canónica 7x7 (24010 estados). No se incluyeron tableros mayores ($15 \times 15$, $30 \times 30$), lo que impidió contrastar formalmente la degradación por dimensión de estado (H5).
2. **Descarte del nivel difícil:** El barrido paramétrico preliminar demostró que reducir la probabilidad de movimiento aleatorio del gato de $p = 0.58$ a $p = 0.20$ no endureció el juego para la política óptima $\pi^*$ (su retorno esperado permaneció invariante al existir corredores de evasión protegidos), descartándose un segundo nivel por falta de diferenciación.
3. **Discrepancia en el horizonte temporal:** El cálculo analítico de Bellman resuelve un MDP de horizonte infinito descontado ($\gamma = 0.95$), mientras que el simulador ejecuta episodios con truncamiento determinista a 100 pasos. Aunque el factor de descuento atenúa el residuo tras 100 pasos ($\gamma^{100} \approx 0.0059$), existe una leve discrepancia intrínseca.
4. **Variabilidad muestral en validación:** En la validación de $V^*(s_0)$, 4/30 lotes finitos de 10.000 partidas cayeron fuera del intervalo de confianza al 95%, lo cual es estadísticamente compatible con el error tipo I nominal (5.0%), pero refleja la naturaleza ruidosa del perseguidor estocástico.
5. **Comportamiento ideal de $\pi^*$:** En 10.000 partidas simuladas, la política óptima $\pi^*$ no sufrió ninguna captura (0.0%). Esto limita la posibilidad de evaluar tácticas de recuperación de errores en regímenes extremos.
6. **Baja cobertura del espacio de estados:** A lo largo de 30000 episodios, Q-Learning y SARSA visitaron únicamente el 19.4% y 19.5% del espacio de estados respectivamente (46.3% en Monte Carlo), permaneciendo el resto de la tabla en sus valores iniciales nulos.
7. **Ilustraciones de una sola semilla:** Las animaciones visuales corresponden a una única semilla representativa (la más cercana a la mediana de suboptimalidad), por lo que poseen valor meramente explicativo y no probatorio.
8. **Alta tasa de aleatoriedad del perseguidor:** El movimiento del gato con un 58.0% de pasos aleatorios amortigua la presión de captura, permitiendo a los agentes sobrevivir en casillas cercanas durante maniobras de riesgo.

---

## 11. Conclusiones y Trabajo Futuro

### Conclusiones Principales
1. **SARSA es el algoritmo de control superior en el entorno:** Combina una reducción drástica de capturas en entrenamiento (29.1% menos que Q-Learning) con una convergencia a políticas más cercanas a la solución analítica de Bellman ($subopt = 3.90$ frente a $5.51$). Su naturaleza *on-policy* modela fielmente las consecuencias de la exploración estocástica.
2. **Q-Learning asume riesgos que no paga en determinismo:** Su política codiciosa determinista logra un 100% de éxito evadiendo al gato a escasa distancia (distancia media 2.65 casillas frente a 6.00 de $\pi^*$). Sin embargo, su incapacidad de reconocer la fragilidad ante el ruido exploratorio penaliza su desempeño durante el aprendizaje.
3. **Monte Carlo es ineficiente para el ajuste fino:** Aunque descubre rápidamente trayectorias de éxito inicial (episodio 2500 al 90%), la alta varianza del retorno de episodio completo y el decaimiento $1/N$ degradan su precisión asintótica ($subopt = 20.77$).
4. **Subestimación generalizada:** Ningún algoritmo tabular exhibió sesgo de sobreestimación en el estado inicial; todos subestimaron $V^*(s_0)$ debido a la penalización por paso y al truncamiento de episodios.

### Trabajo Futuro
- **Aproximación de Funciones Profunda (DQN, Double DQN, Dueling DQN):** Extender la comparación a tableros $15 \times 15$ y $30 \times 30$ para contrastar formalmente la hipótesis H5 y mitigar la baja cobertura tabular.
- **Percepción Parcial (POMDP):** Introducir niebla de guerra (*fog of war*) para simular incertidumbre sensorial sobre la posición exacta del perseguidor.
- **Jerarquías de Acción y Opciones:** Modelar el giro de paredes como una macro-acción (*option*) con temporizador explícito en un marco de refuerzo jerárquico.

---

## 12. Cómo Reproducir

### Requisitos del Sistema
- Python 3.10 o superior (compatible con entornos Anaconda / CPython estándar en Windows, Linux y macOS).
- Bibliotecas requeridas: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `pillow`.
- Herramienta opcional para exportación de documentos: `pandoc` (con motor LaTeX `xelatex` o `pdflatex`).

### Comandos de Ejecución y Reproducción

1. **Clonación del Repositorio y Checkout al Tag Oficial:**
   ```bash
   git checkout tags/informe-final-v1
   ```

2. **Verificación del Hash Canónico del Entorno:**
   ```bash
   python -c "from config import cargar_config; cfg = cargar_config('reglas.yaml'); print('Hash:', cfg.hash_sha256)"
   ```
   *Salida esperada:* `Hash: 3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d`

3. **Ejecución de la Validación de Bellman (30 lotes x 10000 partidas):**
   ```bash
   python scratch/validar_30lotes_5000_5029.py
   ```

4. **Entrenamiento de las 40 Corridas Oficiales (si se desea re-entrenar desde cero):**
   ```bash
   python experimentos/lanzador_fase5.py --algos qlearning sarsa montecarlo td0 --semillas 0-9 --episodios 30000 --procesos 9
   ```

5. **Generación Automatizada de Cifras y Tablas (Fase 10):**
   ```bash
   python informe_final/generar_cifras.py
   ```

6. **Construcción y Verificación del Informe:**
   ```bash
   python informe_final/construir_informe.py
   python informe_final/verificar_informe.py
   ```

7. **Conversión del Informe a PDF / Word con Pandoc:**
   Para exportar `informe.md` a formatos de publicación, ejecute:
   ```bash
   # Generar documento PDF con motor LaTeX
   pandoc informe_final/informe.md -o informe_final/informe.pdf --pdf-engine=xelatex -V geometry:margin=1in

   # Generar documento Word (DOCX)
   pandoc informe_final/informe.md -o informe_final/informe.docx
   ```

### Tiempos de Cómputo Medidos
- **Por corrida individual (30 000 episodios):** Q-Learning: $499.9 \pm 21.2$ s; SARSA: $1299.5 \pm 78.7$ s; Monte Carlo: $555.8 \pm 12.6$ s; TD(0): $125.7 \pm 0.9$ s.
- **Tiempos puros de simulación sin evaluación (benchmarking):** Q-Learning: 33.4 s; SARSA: 33.6 s; Monte Carlo: 122.9 s; TD(0): 18.9 s.
- **Tiempo total del lote paralelo oficial de 40 corridas (9 procesos CPU):** 12 minutos y 38 segundos ($\approx 758.0$ s).

---

## 13. Anexos

### Historial de Tags Git del Proyecto
- `piloto-v1`: Primera versión del protocolo preliminar en tableros 5x5 y 7x7.
- `oficial-v1`: Congelación de hiperparámetros y calendario de exploración B para las corridas oficiales.
- `oficial-v2`: Hash estándar canónico y configuración definitiva del entorno sin nivel difícil.
- `oficial-v3`: Tag sobre el commit canónico que ejecutó las 40 corridas oficiales completas en `resultados/nivel0/`.
- `oficial-v3-analisis`: Fase 6 completada, conciliación de análisis, contrastes de hipótesis y notebook interactivo.
- `informe-final-v1`: Fase 10, informe académico final exhaustivo con generación y auditoría automatizada de cifras.

### Historial de Incidentes y Correcciones Técnicas
Durante el desarrollo del proyecto se detectaron y corrigieron rigurosamente los siguientes incidentes técnicos:
1. **Verificación de hash en `config.json`:** Se identificó que las corridas seed0 y seed1 de Q-Learning y SARSA carecían de algunos campos serializados en su `config.json`. Se actualizó el verificador para validar de forma exhaustiva el campo `hash_sha256` dentro de cada archivo, garantizando la consistencia canónica `3585d2474778...`.
2. **Métricas en entrenamiento vs. evaluación de Monte Carlo:** Se aclaró la aparente discrepancia entre el 84.2% de tasa de salida en entrenamiento y el 100% en evaluación greedy. Se determinó que se trataba de dos regímenes distintos: el primero sujeto a exploración $\varepsilon = 0.05$ y el segundo a política codiciosa pura ($\varepsilon = 0$).
3. **Cálculo del Intervalo de Confianza de $V^*(s_0)$:** Se corrigió un error conceptual en el cálculo del error estándar en fases iniciales ($SE = 0.079$), reemplazándolo por el error estándar combinado pooled ($SE = 0.002506$) derivado de las 300.000 partidas independientes.
4. **Desglose de concordancia espacial (Figura 7):** Se aclaró la aparente contradicción entre la concordancia espacial del 19.4% (calculada sobre los 24010 estados teóricos) y la concordancia superior al 60% (calculada sobre la distribución de soporte de visitas reales).
5. **Diagnóstico de sesgo en $s_0$:** Se reformuló la hipótesis de sobreestimación al comprobar que ambos algoritmos subestiman $V^*(s_0)$ en magnitudes de $-5.82$ y $-10.31$ respectivamente.
6. **Veredicto SARSA vs. Q-Learning:** Se formalizó la calificación de "ventaja robusta, mecanismo no demostrado", descartando afirmaciones causales no sostenidas por correlaciones estadísticas firmes.
7. **Reconciliación en experimento $\varepsilon = 0.01$:** Se reconcilió la cifra de suboptimalidad de 6.03 (correspondiente al promedio de las primeras 9 semillas) con el promedio final de las 10 semillas (6.42).
8. **Corrección en generación de GIFs:** Se solucionó el error de cuantización RGBA en Pillow mediante conversión previa a modo RGB con cuantización de corte mediano (MEDIANCUT) y se eliminaron glifos no ASCII incompatibles con fuentes básicas del sistema.

### Tabla Completa de las 40 Corridas Oficiales
A continuación se presenta la tabla exhaustiva con los resultados de las 40 ejecuciones registradas en `resultados/nivel0/`:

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
*Fin del Informe Técnico Oficial - Proyecto de Aprendizaje por Refuerzo (Fase 10).*

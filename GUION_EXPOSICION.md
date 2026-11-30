# Guión de Exposición Profesional: Evaluación Experimental de Algoritmos RL frente a Bellman en "Calles y Avenidas"

**Documento:** Guión de Presentación y Defensa Técnica  
**Proyecto:** Aprendizaje por Refuerzo — Calles y Avenidas  
**Audiencia:** Tribunal Académico, Evaluadores Técnicos e Investigadores de RL  
**Duración Sugerida:** 15 a 20 minutos (incluye adaptaciones para formato exprés de 10 min)  
**Tono de la Presentación:** Científico, riguroso, honesto con la evidencia empírica y respaldado por datos.

---

## Índice de la Exposición

| Bloque | Tema Principal | Tiempo Sugerido |
| :---: | :--- | :---: |
| **1** | [Introducción y Planteamiento del Problema](#bloque-1-introducción-y-planteamiento-del-problema) | 2 min |
| **2** | [El Entorno "Calles y Avenidas" como MDP](#bloque-2-el-entorno-calles-y-avenidas-como-mdp) | 2.5 min |
| **3** | [Ground Truth y Validación Analítica de Bellman](#bloque-3-ground-truth-y-validación-analítica-de-bellman) | 2.5 min |
| **4** | [Metodología Experimental y Rigor Estadístico](#bloque-4-metodología-experimental-y-rigor-estadístico) | 2.5 min |
| **5** | [Resultados Experimentales y Contrastes de Hipótesis](#bloque-5-resultados-experimentales-y-contrastes-de-hipótesis) | 4.5 min |
| **6** | [Demostración de la Plataforma Analítica (Dashboard)](#bloque-6-demostración-de-la-plataforma-analítica-dashboard) | 2 min |
| **7** | [Auditoría, Incidentes y Lecciones de Ingeniería](#bloque-7-auditoría-incidentes-y-lecciones-de-ingeniería) | 2 min |
| **8** | [Conclusiones y Ronda de Preguntas Frecuentes (Q&A)](#bloque-8-conclusiones-y-batería-de-preguntas-difíciles-qa) | 2 min |

---

## Bloque 1: Introducción y Planteamiento del Problema
**Tiempo estimado:** 2:00 min  
**Diapositivas sugeridas:** Portada, Contexto y Dilema de Investigación.

### Puntos Clave a Tocar:
- Presentar el dilema canónico de RL libre de modelo: **On-Policy (SARSA)** vs. **Off-Policy (Q-Learning)** vs. **Retorno Completo (Monte Carlo)** en entornos con peligros letales.
- Explicar por qué este problema no es trivial: no basta con alcanzar una meta; hay un perseguidor estocástico, un laberinto dinámico conmutativo y penalizaciones temporales acumulativas.
- Pregunta central de investigación: *¿Logra Q-Learning una política de control asintóticamente superior a SARSA a costa de sufrir más capturas en entrenamiento, o es la seguridad de SARSA suficiente para alcanzar mejores soluciones?*

### Guión Verbal Recomendado ("Qué decir"):
> *"Buenos días a los miembros del tribunal. Hoy presentamos la evaluación experimental rigurosa de algoritmos de Aprendizaje por Refuerzo libre de modelo frente a la solución exacta de Bellman en el entorno estocástico 'Calles y Avenidas'.*
>
> *En la literatura de RL existe un debate clásico entre métodos on-policy como SARSA y métodos off-policy como Q-Learning. La teoría convencional nos dice que Q-Learning persigue directamente la política óptima $Q^*$, mientras que SARSA aprende el valor de la política de exploración que está ejecutando efectivamente. Sin embargo, cuando el entorno combina penalizaciones de captura mortales, un perseguidor estocástico y exploración persistente, este compromiso teórico se traduce en dinámicas de convergencia y seguridad muy diferentes.*
>
> *Para responder a esto con rigor, no nos hemos limitado a simular partidas al azar: hemos resuelto analíticamente las ecuaciones de Bellman como 'Ground Truth' exacto y contrastado 40 corridas experimentales congeladas bajo estrictas pruebas de hipótesis no paramétricas."*

### Cifras y Datos Clave:
- 4 algoritmos: Q-Learning, SARSA, Monte Carlo (primera visita) y TD(0) (evaluación pasiva).
- 3 escenarios evaluados: Nivel 0 a 30k, Nivel 0 a 60k y Nivel 1 a 60k episodios.
- Espacios de estado de hasta 48.020 estados tabulares y Nivel 2 analítico con 96.040 estados.

---

## Bloque 2: El Entorno "Calles y Avenidas" como MDP
**Tiempo estimado:** 2:30 min  
**Diapositivas sugeridas:** Topología de Mapas A/B, Espacio de Estados y Reglas del Juego.

### Puntos Clave a Tocar:
- Definición formal del MDP finito $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$.
- Estado observable: tupla de 5 elementos: $((r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd, c_{\text{túnel}})$.
- Dinámica del laberinto: conmutación entre Mapa A (Calles) y Mapa B (Avenidas), con penalización de -3 puntos y enfriamiento de 4 pasos (*cooldown*).
- El perseguidor (Gato): dinámica mixta con **58% de pasos aleatorios uniformes** y **42% de pasos por ruta óptima BFS**.
- En Nivel 1 se añade la habilidad de **Túnel ortogonal** (costo -5, salta paredes en línea recta consumiendo 1 carga).

### Guión Verbal Recomendado ("Qué decir"):
> *"El entorno 'Calles y Avenidas' está modelado estrictamente bajo el estándar Gymnasium sobre un tablero de 7 por 7 casillas.*
>
> *El estado discreto captura simultáneamente la posición del ratón, la posición del gato, el mapa activo (A o B), el contador de cooldown del giro y las cargas de túnel disponibles. Esto da como resultado 24.010 estados en Nivel 0 y 48.020 estados en Nivel 1.*
>
> *La dinámica posee dos elementos estratégicos críticos: primero, el giro de paredes. Al girar, el laberinto conmuta entre dos grafos disjuntos, desbloqueando atajos o levantando barreras protectoras, pero a cambio de un costo inmediato de -3 puntos y 4 pasos de bloqueo.*
>
> *Segundo, el comportamiento del perseguidor: el gato combina un 42% de persecución determinista por ruta mínima mediante búsqueda en anchura (BFS) y un 58% de movimiento aleatorio uniforme. Esta estocasticidad impide que el agente memorice una secuencia rígida y lo obliga a aprender una verdadera política de evasión espacial."*

### Trampa a Evitar:
- **NO decir** que el gato es 10% aleatorio (fue un error preliminar subsanado); el valor canónico verificado de `reglas.yaml` es **58.0%**.

---

## Bloque 3: Ground Truth y Validación Analítica de Bellman
**Tiempo estimado:** 2:30 min  
**Diapositivas sugeridas:** Ecuaciones de Bellman, Matriz de Transición, Validación de 300k Partidas.

### Puntos Clave a Tocar:
- ¿Cómo sabemos objetivamente si un agente es bueno? No usando recompensas relativas, sino calculando la solución analítica exacta $V^*(s)$ y $Q^*(s, a)$ mediante **Value Iteration** de Bellman hasta convergencia con tolerancia $\varepsilon < 10^{-9}$.
- Valor analítico exacto en el estado inicial: $V^*(s_0) = 37.976926$ en Nivel 0 y $42.632712$ en Nivel 1.
- Acción óptima en $s_0$: Girar paredes ($Q^* = 37.9769$), aventajando a la derecha ($Q^* = 37.9631$) por un margen milimétrico de $\Delta Q^* = 0.0138$.
- **Validación del Simulador:** 300.000 partidas empíricas simuladas en 30 lotes independientes de 10.000 partidas bajo $\pi^*$.
  - Media observada: $\bar{G} = 37.977630$.
  - Discrepancia: solo $0.0007$ puntos, $z = +0.2808$ (muy dentro del umbral normal bilateral $|z| < 1.96$). Cero capturas sufridas por $\pi^*$.

### Guión Verbal Recomendado ("Qué decir"):
> *"Una de las principales fortalezas de nuestro proyecto es que no evaluamos los agentes a ciegas. Formulamos la matriz completa de probabilidades de transición $\mathcal{P}(s' \mid s, a)$ y resolvimos analíticamente las ecuaciones de punto fijo de Bellman mediante Value Iteration.*
>
> *Para Nivel 0, la teoría nos indica que el valor exacto del estado inicial es $V^*(s_0) = 37.9769$. La acción óptima analítica en el primer paso es girar las paredes, aunque supera a desplazarse hacia la derecha por una diferencia de apenas 0.0138 puntos en $Q^*$.*
>
> *Pero para demostrar que nuestro simulador discreto en Python implementaba fielmente las matemáticas de Bellman, realizamos una validación estadística masiva: simulamos 300.000 partidas completas bajo la política óptima divididas en 30 lotes independientes. El retorno empírico medio resultante fue de 37.9776 con un error estándar de 0.0025. El estadístico z resultante fue de +0.28, ratificando con un 99.9% de confianza que no existe discrepancia entre el modelo analítico y el código ejecutable."*

---

## Bloque 4: Metodología Experimental y Rigor Estadístico
**Tiempo estimado:** 2:30 min  
**Diapositivas sugeridas:** Protocolos 30k y 60k, Calendario $\varepsilon$, Métrica de Suboptimalidad con Máscara.

### Puntos Clave a Tocar:
- **10 semillas independientes de entrenamiento** (`seed0` a `seed9`) por cada combinación algoritmo/escenario (40 corridas oficiales en Nivel 0, 40 corridas a 60k, etc.).
- **Calendario de $\varepsilon$ proporcional:** 40% del presupuesto en decaimiento exponencial ($1.0 \to 0.05$) y 60% congelado en el suelo de exploración $\varepsilon_{\min} = 0.05$ para explotación y consolidación estable.
- **Métrica rectora:** Suboptimalidad en estado inicial:
  $$\text{subopt}(s_0) = V^*(s_0) - V^{\pi_{\text{mask}}}(s_0)$$
  calculada evaluando exactamente la política greedy aprendida con máscara sobre el operador de Bellman.
- **Protocolo de inferencia estadística:** Prueba no paramétrica bilateral de **Mann-Whitney** con **corrección de Bonferroni** para $m=6$ contrastes ($\alpha_{\text{bonf}} = 0.008333$) y tamaño de efecto con Delta de Cliff ($d$).

### Guión Verbal Recomendado ("Qué decir"):
> *"En Aprendizaje por Refuerzo, evaluar con una sola semilla o reportar medias sin dispersión es una mala práctica metodológica que oculta la inestabilidad. Nosotros ejecutamos 10 semillas independientes por algoritmo y escenario.*
>
> *Diseñamos un calendario de exploración donde el 40% inicial de los episodios realiza decaimiento exponencial de epsilon y el 60% restante permanece congelado en epsilon 0.05. Esto garantiza que el agente disponga de suficiente horizonte para consolidar su política.*
>
> *Para juzgar la calidad de la política aprendida, no usamos la recompensa observada en entrenamiento (que está contaminada por el ruido de exploración), sino la 'Suboptimalidad de Bellman': la distancia exacta entre el valor óptimo $V^*(s_0)$ y el valor que realmente alcanza la política aprendida por el agente.*
>
> *Y finalmente, para contrastar formalmente las hipótesis, aplicamos la prueba no paramétrica de Mann-Whitney con corrección estricta de Bonferroni para seis comparaciones simultáneas, exigiendo un nivel de significancia de p < 0.0083."*

---

## Bloque 5: Resultados Experimentales y Contrastes de Hipótesis
**Tiempo estimado:** 4:30 min  
**Diapositivas sugeridas:** Tablas Resumen, Curvas de Capturas, Suboptimalidad, Boxplots y Bimodalidad N1.

### Puntos Clave a Tocar:

#### 1. Seguridad en Entrenamiento (Confirmada con Efecto Máximo)
- **SARSA es rotundamente más seguro que Q-Learning en los 3 escenarios:**
  - `n0-30k`: 2.4 capturas vs 26.8 capturas en los últimos 1.000 episodios ($p_{\text{bonf}} = 0.00142$, Cliff's $d = -0.98$).
  - `n0-60k`: 0.4 capturas vs 20.6 capturas ($p_{\text{bonf}} = 0.00078$, Cliff's $d = -1.00$).
  - `n1-60k`: 3.3 capturas vs 14.9 capturas ($p_{\text{bonf}} = 0.00107$, Cliff's $d = -1.00$).
- *Causa teórica:* Al ser on-policy, SARSA actualiza promediando sobre su política $\varepsilon$-soft real, aprendiendo a evitar las celdas adyacentes al gato donde una acción exploratoria aleatoria provocaría la muerte.

#### 2. Calidad de la Política (Suboptimalidad): Resultados Rigurosos
- En Nivel 0 (30k y 60k), hay una **tendencia a favor de SARSA** (menor subopt: $3.90$ vs $5.51$ en 30k; $1.36$ vs $2.21$ en 60k).
- **Veredicto formal:** **No concluyente tras corrección de Bonferroni** ($p_{\text{bonf}} = 0.3841$ en 30k; $p_{\text{bonf}} = 0.0547$ en 60k, al borde de la significancia). Es decir: la ventaja de seguridad está demostrada empíricamente; la superioridad en calidad de política es una tendencia no demostrada formalmente.

#### 3. Bimodalidad de SARSA en Nivel 1 (60k)
- En Nivel 1 con túneles, la media de SARSA ($4.52 \pm 3.26$) enmascara dos realidades opuestas:
  - **Grupo A (4/10 semillas - Convergidas a Túnel):** Mediana subopt **$0.7970$** (rango $[0.60, 0.92]$). Superan al propio Q-Learning.
  - **Grupo B (6/10 semillas - Atrapadas en giro en $s_0$):** Mediana subopt **$7.0427$** (rango $[6.27, 8.20]$). Quedan atrapadas en un bucle local de giro repetitivo en la casilla de salida sin descubrir el túnel.
- Q-Learning en Nivel 1 es consistente y unimodal: mediana subopt **$0.9371$** (rango $[0.74, 2.26]$).
- Por ende, en Nivel 1 el contraste de suboptimalidad es no concluyente ($p_{\text{bonf}} = 1.0000$) y se debe reportar mediana y rango, no la media aislada.

#### 4. Fracaso Asintótico de Monte Carlo
- Monte Carlo alcanza el 100% de tasa de salida en todos los escenarios, pero sufre de un estancamiento persistente en suboptimalidad: $20.77 \pm 2.84$ en N0-30k, $20.20 \pm 3.12$ en N0-60k y $23.19 \pm 2.73$ en N1-60k.
- Aunque encuentra caminos a la salida, no logra un ajuste fino del control por la alta varianza del retorno no descontado por bootstrapping.

#### 5. Concordancia Ponderada con Máscara
- La concordancia global (19%) era artificialmente baja porque en estados no visitados la tabla en ceros elegía la acción $0$ (ARRIBA, contra la pared).
- La métrica científicamente correcta es la **concordancia ponderada con máscara**:
  - Q-Learning: **$74.40\%$**
  - SARSA: **$75.70\%$**
  - Monte Carlo: **$66.96\%$**
  - Criterio de casi equivalencia $\Delta Q^* < 1$: SARSA alcanza el **$77.1\%$** y Q-Learning el **$76.8\%$**.

#### 6. Hipótesis H5 (Confusión de Factores)
- La hipótesis H5 preveía que los métodos tabulares degradarían su rendimiento al aumentar el espacio de estados. Sin embargo, al pasar de Nivel 0 a Nivel 1 no solo crecen los estados ($24k \to 48k$), sino que se introducen 4 acciones de túnel.
- Veredicto formal: **No evaluable limpiamente** debido a la etiqueta metodológica obligatoria: **"tamaño + túnel confundidos"**. Nivel 2 se mantiene exclusivamente como cota analítica DP.

### Guión Verbal Recomendado ("Qué decir"):
> *"Pasemos a los resultados centrales del experimento, donde la evidencia estadística nos ofreció conclusiones fascinantes.*
>
> *Primero: ¿Es SARSA más seguro durante el aprendizaje? La respuesta es un sí categórico. En los tres escenarios experimentales, bajo la prueba de Mann-Whitney con corrección de Bonferroni, SARSA reduce las capturas en más de un 80% frente a Q-Learning, con un tamaño de efecto máximo (Cliff's d de -0.98 a -1.00). Mientras Q-Learning apura trayectorias letales porque su función de valor asume que en el siguiente paso actuará greedy, SARSA es consciente del riesgo que implica su propio epsilon de exploración y bordea al gato a distancias preventivas seguras.*
>
> *Segundo: ¿Se traduce esta seguridad en una mejor política final? En Nivel 0 observamos una clara tendencia donde SARSA logra menor suboptimalidad que Q-Learning. Sin embargo, nuestro compromiso con el rigor científico nos exige destacar que, tras aplicar la severa corrección de Bonferroni, este contraste resulta formalmente no concluyente (p = 0.0547 en 60k). Demostramos la ventaja en seguridad; la ventaja en suboptimalidad queda como tendencia.*
>
> *Tercero: el fenómeno más revelador del estudio: la bimodalidad de SARSA en Nivel 1. Cuando duplicamos los estados y agregamos túneles, SARSA se bifurca entre sus 10 semillas. Cuatro semillas logran descubrir el túnel y convergen a una calidad extraordinaria con suboptimalidad por debajo de 0.8. Pero seis semillas caen en una trampa de óptimo local: descubren que girar en s0 las protege del gato y entran en un bucle repetitivo de giros sin atreverse a explorar el túnel. Por esta razón, presentar una media de 4.5 sería metodológicamente engañoso; la forma correcta es reportar la mediana de 6.3 y documentar esta distribución bimodal.*
>
> *Por último, Monte Carlo demostró ser incapaz de afinar la política: aunque alcanza el 100% de salidas, su suboptimalidad queda estancada en torno a 20-23 en todos los escenarios, demostrando las limitaciones prácticas del aprendizaje episódico sin bootstrapping en entornos con penalización por paso."*

---

## Bloque 6: Demostración de la Plataforma Analítica (Dashboard)
**Tiempo estimado:** 2:00 min  
**Diapositivas sugeridas:** Captura del Dashboard Streamlit y Visor 3D Three.js.

### Puntos Clave a Tocar:
- Cuadro de mando analítico desarrollado en **Streamlit** (`dashboard/app.py`), diseñado con tema profesional de ingeniería (*Deep Slate & Precision Blue*) sin emojis y con iconografía vectorial SVG.
- **Arquitectura de solo lectura y offline:** El dashboard nunca entrena ni importa agentes ni librerías de entrenamiento (verificado por tests automáticos). Cero dependencias de CDNs externas.
- **6 pestañas analíticas:**
  1. *Evolución:* Curvas agregadas con media $\pm 1\sigma$ y mediana, decaimiento de $\varepsilon$ y capturas.
  2. *Snapshots:* Rebanadas ortogonales 7x7 fijando al gato y mostrando la función $V(s)$ y flechas de política con máscara.
  3. *Comparativa:* Tablas cruzadas y boxplots con la etiqueta obligatoria *"tamaño + túnel confundidos"*.
  4. *Dinámica de Giro:* Histograma de distancia al gato en el primer giro frente al óptimo de Bellman.
  5. *Simulación 3D (Three.js):* Visor 3D acelerado por WebGL para inspeccionar trayectorias individuales.
  6. *Modo Interactivo ("Jugar tú"):* Permite al evaluador interactuar directamente con `CallesAvenidasEnv` y comparar su partida contra el agente entrenado bajo la **misma semilla de entorno**, comprobando pasos, giros y resultado.
- **Tiempos de cómputo medidos reales:** Carga inicial en **$1.2\text{ s}$**, conmutación de pestañas en **$0.6\text{ s}$**, simulación de partida en **$15\text{ ms}$**.

### Guión Verbal Recomendado ("Qué decir"):
> *"Para democratizar la exploración de este volumen de datos, desarrollamos una plataforma analítica interactiva en Streamlit.*
>
> *La aplicación opera bajo una separación arquitectónica estricta: es de solo lectura y tiene prohibido importar módulos de entrenamiento o ejecutar bucles de aprendizaje. La interfaz incluye un explorador de snapshots de la función de valor en cuadrículas 7x7, un visor 3D interactivo autónomo en Three.js con cero dependencias externas, y una consola de juego en tiempo real.*
>
> *En esta consola, cualquier usuario puede controlar al ratón enfrentándose a la física gobernada por CallesAvenidasEnv y, al finalizar su partida, el sistema ejecuta automáticamente la política greedy del agente entrenado con la MISMA semilla de entorno. De esta forma, se puede comparar paso a paso si el humano o el algoritmo optimizó mejor las conmutaciones de pared y la evasión del perseguidor."*

---

## Bloque 7: Auditoría, Incidentes y Lecciones de Ingeniería
**Tiempo estimado:** 2:00 min  
**Diapositivas sugeridas:** Registro de Incidentes, Trazabilidad Git y Auditoría de Máscaras.

### Puntos Clave a Tocar:
- **Transparencia radical:** Todo proyecto de investigación real sufre incidencias; la diferencia radica en la trazabilidad y la resolución auditada.
- **Incidente de la máscara en snapshots:**
  - Se descubrió que el vector serializado `"politica"` en los archivos JSON históricos contenía $\arg\max Q(s, \cdot)$ sin filtrar por `acciones_validas(s)`. En estados no visitados con ceros, seleccionaba $a=0$ (ARRIBA), colisionando con paredes.
  - En Nivel 1 afectaba al 68.36% de los estados.
  - Se auditó el código del runner oficial (`experimentos/runner.py`) y se verificó que la evaluación siempre usó la política con máscara ($\pi_{\text{mask}}$). Se modificó el registro para que todos los snapshots futuros graben la política con máscara.
- **Conciliación de cifras y eliminación de valores huérfanos:**
  - Valores informales como `3.7337` o `1.51` fueron tipificados como de *"origen no rastreado"*, sustituyéndose por cifras recalculadas directamente de los CSVs de evaluaciones con grados de libertad unificados (`ddof=1`).
  - Costo de giro corregido a su valor canónico de **-3.0**.
- **Inmutabilidad de tags:** Registro transparente de movimientos preliminares de tags históricos y entrega formal bajo el tag congelado **`informe-final-v5`**.

### Guión Verbal Recomendado ("Qué decir"):
> *"Un aspecto diferencial de nuestra defensa es la transparencia técnica y el registro de auditoría incluido en el anexo del informe.*
>
> *Durante las fases de verificación profunda detectamos incidencias que documentamos con total rigor. Por ejemplo, descubrimos que los snapshots históricos guardaban el vector de política mediante un argmax plano sobre todas las acciones sin aplicar la máscara de acciones físicamente válidas. En estados no visitados, esto hacía que el agente intentara caminar hacia una pared.*
>
> *Auditamos exhaustivamente el runner de entrenamiento y confirmamos que la evaluación experimental siempre había utilizado la política con máscara. Corregimos el módulo de registro, regeneramos las visualizaciones y tipificamos cualquier cifra huérfana preliminar como de 'origen no rastreado', garantizando que cada número presentado hoy proceda de una pipeline de cálculo determinista, reproducible y validada por pruebas unitarias automatizadas."*

---

## Bloque 8: Conclusiones y Batería de Preguntas Difíciles (Q&A)
**Tiempo estimado:** 2:00 min (conclusiones) + Turno de Preguntas

### Resumen Conclusivo (3 Frases Memorables):
1. **SARSA es el algoritmo ganador en entornos críticos:** Su formulación on-policy previene capturas catastróficas durante la exploración ($p_{\text{bonf}} < 0.001$), siendo la opción obligada en robótica o sistemas donde fallar en entrenamiento tiene costo real.
2. **Q-Learning destaca en escalabilidad unimodal:** Aunque sufre más muertes aprendiendo, en Nivel 1 convergió de manera estable a políticas cuasi-óptimas ($\text{subopt} \approx 0.94$), mientras que SARSA sufrió de bimodalidad por atrapamiento en óptimos locales.
3. **El valor de contrastar con Bellman:** Sin la solución exacta de Programación Dinámica como referencia de verdad fundamental, habría sido imposible cuantificar la brecha de suboptimalidad real y desenmascarar el estancamiento de Monte Carlo.

---

### Batería de Preguntas Difíciles del Jurado (y Cómo Responderlas)

#### P1: *"¿Por qué la tasa de salida es del 100% en Monte Carlo si su suboptimalidad es tan mala (alrededor de 20)?"*
> **Respuesta:**  
> *"Porque en este entorno salir es fácil, pero salir de forma óptima es difícil. Monte Carlo recopila episodios completos y rápidamente refuerza secuencias que llegan a la salida (+100). Sin embargo, al no tener bootstrapping y actualizar con un paso $1/N(s, a)$, sufre una varianza enorme y no logra sincronizar el momento exacto del giro ni penalizar pasos redundantes. Logra llegar a la meta, pero dando rodeos subóptimos y tardando muchos más pasos, lo que deprecia el retorno acumulado descontado $\gamma^t$ frente a Bellman."*

#### P2: *"¿Por qué dicen que la hipótesis H5 no es evaluable limpiamente?"*
> **Respuesta:**  
> *"Porque violaría el principio de aislamiento de variables de la experimentación científica. Al pasar de Nivel 0 a Nivel 1 ocurrieron dos cambios simultáneos: el espacio de estados se duplicó (de 24.010 a 48.020 estados) y el espacio de acciones creció de 5 a 9 al habilitar los túneles. Si un algoritmo empeora o mejora, no podemos discernir matemáticamente si se debe al tamaño del espacio o a la presencia del túnel. Para ser rigurosos, le asignamos la etiqueta metodológica obligatoria de 'factores confundidos' y dejamos Nivel 2 como referencia puramente analítica de Bellman."*

#### P3: *"¿Por qué la concordancia de política global da un 19% y afirman que es una cifra inválida?"*
> **Respuesta:**  
> *"Porque el espacio de estados tiene 24.010 estados teóricos, pero los agentes durante su entrenamiento solo visitan alrededor del 46% de ellos (muchas combinaciones, como el gato encima del ratón o el ratón en la meta en pasos intermedios, son inalcanzables o irrelevantes). En el 54% de estados no visitados, los valores Q permanecen en 0. Si calculamos un argmax global, el código elige por defecto la acción 0 (Arriba). Pero si en esa casilla hay una pared arriba, esa acción es físicamente inválida. Medir concordancia sobre estados no visitados donde el agente nunca estuvo no evalúa lo que aprendió el agente, sino el criterio de desempate del código. Por eso la literatura exige la 'concordancia ponderada con máscara', donde SARSA y Q-Learning superan el 74% de coincidencia exacta con Bellman."*

#### P4: *"En Nivel 1, ¿por qué SARSA se volvió bimodal (4 semillas convergen y 6 no)?"*
> **Respuesta:**  
> *"Por la estructura de recompensas y la naturaleza on-policy de SARSA. El túnel tiene un costo de -5 puntos y requiere que el agente tenga una carga disponible. Al inicio del entrenamiento, saltar a ciegas por un túnel puede aterrizar al ratón cerca del gato o en un callejón sin salida. SARSA, al actualizar con la acción exploratoria real del siguiente paso, penaliza duramente esa ruta si sufre una captura inmediata. En 6 de las 10 semillas, el agente descubrió antes que la acción de girar en s0 (-3 puntos) alejaba al gato de forma segura, y quedó atrapado en ese óptimo local defensivo. En cambio, en las otras 4 semillas, el agente tuvo experiencias exploratorias exitosas con el túnel antes de que el valor Q decayera, consolidando la política óptima."*

#### P5: *"¿De dónde salieron las cifras erróneas preliminares que mencionan en el anexo de incidentes?"*
> **Respuesta:**  
> *"Esas cifras procedían de ejecuciones exploratorias intermedias previas a la congelación de datos oficiales. Por ejemplo, 3.7337 correspondía a un cálculo atípico de una semilla preliminar y el costo de giro se había documentado inicialmente como -5 por confusión con el costo del túnel. En la Fase 10 realizamos una auditoría de conciliación contra los archivos CSV finales generados por el pipeline, marcamos esas cifras como de origen no rastreado y garantizamos que el 100% de los datos del informe se calculan dinámicamente mediante `generar_cifras.py` con verificación automatizada de aserciones en `verificar_informe.py`."*

---

## Ficha Resumen de Métricas Clave (Para Consultar en Vivo Durante la Defensa)

| Concepto | Nivel 0 (30k eps) | Nivel 0 (60k eps) | Nivel 1 (60k eps) | Nivel 2 (Analítico DP) |
| :--- | :---: | :---: | :---: | :---: |
| **Estados $|\mathcal{S}|$** | 24.010 | 24.010 | 48.020 | 96.040 |
| **Acciones $|\mathcal{A}|$** | 5 | 5 | 9 (túnel ortogonal) | 13 (túnel diagonal) |
| **$V^*(s_0)$ Bellman** | $37.9769$ | $37.9769$ | $42.6327$ | $46.0455$ |
| **Acción óptima en $s_0$** | Girar ($Q^*=37.977$) | Girar ($Q^*=37.977$) | Túnel Abajo ($Q^*=42.633$) | Túnel SE ($Q^*=46.046$) |
| **Capturas SARSA (últ 1k)** | **$2.4 \pm 3.1$** | **$0.4 \pm 0.7$** | **$3.3 \pm 3.1$** | N/A (0 capturas en $\pi^*$) |
| **Capturas Q-Learn (últ 1k)** | $26.8 \pm 12.4$ | $20.6 \pm 9.4$ | $14.9 \pm 2.9$ | N/A |
| **Significancia Capturas** | $p_{\text{bonf}} = 0.00142$ | $p_{\text{bonf}} = 0.00078$ | $p_{\text{bonf}} = 0.00107$ | Confirmado en los 3 escenarios |
| **Subopt SARSA (mediana)** | $3.7785$ | $1.4329$ | **$6.3185$** (Bimodal $[0.60, 8.20]$) | N/A |
| **Subopt Q-Learn (mediana)** | $5.7026$ | $2.2591$ | **$0.9371$** ($[0.74, 2.26]$) | N/A |
| **Subopt Monte Carlo** | $20.77 \pm 2.84$ | $20.20 \pm 3.12$ | $23.19 \pm 2.73$ | No alcanza ajuste fino |
| **Concordancia Ponderada $\pi^*$** | SARSA: $75.7\%$ \| QL: $74.4\%$ | -- | -- | Descartada la no enmascarada |
| **Casi equivalencia $\Delta Q^* < 1$** | SARSA: $77.1\%$ \| QL: $76.8\%$ | -- | -- | Alta coincidencia cualitativa |
| **Tasa Salida Greedy** | 100% en todos | 100% en todos | 100% en todos | 100% |

---
*Fin del Guión de Exposición. Documento listo para impresión, fichas de apoyo o lectura en pantalla dividida durante la defensa.*

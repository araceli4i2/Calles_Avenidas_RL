# Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico "Calles y Avenidas"

**Autor:** Equipo de Investigación en Aprendizaje por Refuerzo  
**Fecha:** 22 de noviembre de 2026  
**Entorno Canónico:** Calles y Avenidas (Hash SHA256: `{{hash_sha256}}`)  
**Tags del Repositorio:** `piloto-v1`, `oficial-v1`, `oficial-v2`, `oficial-v3`, `oficial-v3-analisis`, `informe-final-v1`  

---

## 1. Resumen

Este informe presenta la evaluación experimental de cuatro algoritmos de aprendizaje por refuerzo libre de modelo (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) frente a la solución exacta de Programación Dinámica en el entorno estocástico *Calles y Avenidas* ({{tamano_tablero_desc}}, {{num_estados}} estados). Sobre un protocolo de 40 ejecuciones independientes (10 semillas por algoritmo, {{episodios_totales}} episodios), contrastamos convergencia, seguridad y fidelidad a la política óptima $\pi^*$. SARSA logra menor suboptimalidad final frente a Q-Learning ($V^*(s_0) - V^{\pi}(s_0) = {{sarsa_subopt_mean}} \pm {{sarsa_subopt_std}}$ frente a ${{ql_subopt_mean}} \pm {{ql_subopt_std}}$) y reduce en un {{reduccion_capturas_sarsa_pct}}% las capturas en entrenamiento ({{sarsa_caps_tot_mean}} frente a {{ql_caps_tot_mean}}), si bien el test de recompensa no es concluyente ($p = {{h1_p_rec}}$). Q-Learning aprende sincronizaciones reactivas milimétricas con cero capturas deterministas, pero gira peligrosamente cerca del perseguidor. Monte Carlo alcanza la meta rápidamente pero con alta varianza y pobre optimización ($subopt = {{mc_subopt_mean}} \pm {{mc_subopt_std}}$). TD(0) aproxima $V^{\pi}$ con error ponderado ${{td0_rmse_pond_mean}} \pm {{td0_rmse_pond_std}}$. El veredicto formal entre SARSA y Q-Learning se califica como *ventaja robusta, mecanismo no demostrado*, descartándose sobreestimación en $s_0$ y hallándose subestimación generalizada.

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

El entorno simula una cuadrícula bidimensional de dimensiones {{tamano_tablero_desc}} con dinámica estocástica y obstáculos orientables.

### Espacio de Estados y Acciones
Un estado observable se define por la tupla:

$$s = \left( (r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd \right)$$

donde $(r_{\text{rat}}, c_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la coordenada del ratón, $(r_{\text{gat}}, c_{\text{gat}}) \in \{0, \dots, 6\}^2$ la coordenada del gato, $m \in \{0, 1\}$ denota el mapa activo (0 para Mapa A, 1 para Mapa B), y $cd \in \{0, 1, 2, 3, 4\}$ es el contador de enfriamiento de la acción de giro. La cardinalidad total del espacio es:

$$|\mathcal{S}| = 49 \times 49 \times 2 \times 5 = {{num_estados}} \text{ estados}$$

El conjunto de acciones contiene $|\mathcal{A}| = {{num_acciones}}$ acciones discretas:
- $0$: ARRIBA (movimiento cardinal norte)
- $1$: ABAJO (movimiento cardinal sur)
- $2$: IZQUIERDA (movimiento cardinal oeste)
- $3$: DERECHA (movimiento cardinal este)
- $4$: GIRAR_PAREDES (alterna el mapa activo $A \leftrightarrow B$, solo admisible si $cd = 0$)

### Dinámica de Giro y Cooldown
Al ejecutarse la acción de giro ($a = 4$), el mapa de paredes conmuta instantáneamente ($A \to B$ o $B \to A$), el enfriamiento se establece en $cd = {{cooldown_giro}}$ pasos, y se aplica una penalización inmediata de {{rec_giro}} puntos. En cada paso ordinario subsiguiente, si $cd > 0$, el contador decrementa en 1 unidad hasta alcanzar 0.

### Comportamiento Estocástico del Perseguidor (Gato)
En cada paso de tiempo, el gato ejecuta un movimiento estocástico:
- Con probabilidad $p = {{prob_gato_aleatorio}}$ ({{prob_gato_aleatorio_pct}}%): selecciona equiprobablemente una de las casillas contiguas transitables.
- Con probabilidad $1 - p = {{prob_gato_bfs}}$ ({{prob_gato_bfs_pct}}%): sigue la ruta más corta óptima hacia el ratón calculada mediante Breadth-First Search (BFS) sobre el mapa de paredes actualmente activo.

### Estructura de Recompensas
- **Llegada a la meta:** $+{{rec_salida}}$ y finalización inmediata del episodio.
- **Captura por el gato:** ${{rec_captura}}$ y finalización inmediata del episodio.
- **Paso ordinario:** ${{rec_paso}}$ (costo temporal de transición).
- **Choque con pared o borde:** ${{rec_choque}}$ (permanece en la misma casilla).
- **Agotamiento de horizonte:** ${{rec_timeout}}$ (si se alcanzan los {{horizonte_max}} pasos sin salida ni captura).
- **Acción de giro:** ${{rec_giro}}$ puntos de costo de activación.

![Mapas A y B del Tablero 7x7](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/mapas/mapas_7x7.png)
*Figura: Topología de paredes en Mapa A y Mapa B para la cuadrícula 7x7 del juego.*

A continuación se resume la especificación canónica derivada de `reglas.yaml`:

| Parámetro | Definición / Valor Canónico |
|---|---|
| Dimensiones del Tablero | {{tamano_tablero_desc}} casillas |
| Cardinalidad $|\mathcal{S}|$ | {{num_estados}} estados discretos |
| Cardinalidad $|\mathcal{A}|$ | {{num_acciones}} acciones discretas |
| Coordenada Inicial Ratón | $(0, 0)$ (Esquina superior izquierda) |
| Coordenada Inicial Gato | $(1, 5)$ (Zona superior derecha) |
| Coordenada Salida (Meta) | $(6, 6)$ (Esquina inferior derecha) |
| Cooldown de Giro | {{cooldown_giro}} pasos |
| Costo de Giro | {{rec_giro}} |
| Dinámica Gato | {{prob_gato_aleatorio_pct}}% aleatorio, {{prob_gato_bfs_pct}}% BFS mapa activo |
| Factor de Descuento $\gamma$ | {{gamma_2dec}} |
| Tasa de Aprendizaje $\alpha$ | {{alpha_1dec}} |
| Calendario $\varepsilon$ | Decaimiento exponencial de {{eps_inicio_1dec}} a {{eps_min_2dec}} en ep {{eps_ep_decay}} |
| Episodios Totales | {{episodios_totales}} episodios por corrida |
| Semillas Evaluadas | 10 semillas independientes (0 a 9) por algoritmo |
| Hash SHA256 Canónico | `{{hash_sha256}}` |

*(Consúltese el archivo de datos tabulares completo en [tabla_reglas_entorno.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_reglas_entorno.csv)).*

---

## 5. Metodología

### Solución Exacta de Programación Dinámica (Ground Truth)
Se implementó el algoritmo de *Value Iteration* sobre la formulación matricial completa de $\mathcal{P}(s' \mid s, a)$, alcanzando convergencia numérica con criterio de parada $\|V_{k+1} - V_k\|_{\infty} < {{tolerancia_bellman}}$. La función valor óptima calculada en el estado inicial canónico $s_0 = ((0, 0), (1, 5), 0, 0)$ es:

$$V^*(s_0) = {{v_star_s0}}$$

El vector de valores de acción $Q^*(s_0, \cdot)$ obtenido por Bellman es:
- $Q^*(s_0, \text{ARRIBA}) = {{q_star_s0_arriba}}$
- $Q^*(s_0, \text{ABAJO}) = {{q_star_s0_abajo}}$
- $Q^*(s_0, \text{IZQUIERDA}) = {{q_star_s0_izq}}$
- $Q^*(s_0, \text{DERECHA}) = {{q_star_s0_der}}$
- $Q^*(s_0, \text{GIRAR\_PAREDES}) = {{q_star_s0_girar}}$

La acción óptima según Bellman es $a^* = \text{ {{accion_opt_s0_nombre}} }$, aventajando a la segunda mejor opción (DERECHA) por un margen mínimo de $\Delta Q^* = {{delta_q_opt_segunda_4dec}}$ puntos.

### Protocolo de Entrenamiento y Evaluación
Se ejecutaron 40 corridas de entrenamiento correspondientes a 4 algoritmos (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) cruzados con 10 semillas fijas ($0, \dots, 9$). Cada corrida constó de {{episodios_totales}} episodios continuos.

Cada {{eval_frecuencia}} episodios se congeló la política codiciosa determinista del agente ($\varepsilon = 0$) y se evaluó a lo largo de {{eval_num_partidas}} partidas independientes con semillas desacopladas de evaluación. La métrica primaria de cercanía al óptimo se definió como la **suboptimalidad en el estado inicial**:

$$\text{subopt}(s_0) = V^*(s_0) - V^{\pi}(s_0)$$

donde $V^{\pi}(s_0)$ se calcula resolviendo el sistema de ecuaciones lineales exacto de la política aprendida sobre el modelo matricial de transición de Bellman.

> [!NOTE] Limitación de las métricas RMSE ponderado y RMSE en estados frecuentes
> Métricas globales como $RMSE_{\text{pond}}$ o $RMSE_{v10}$ miden la precisión numérica de toda la tabla $Q(s, a)$. Sin embargo, en problemas de control con espacio amplio, un agente puede ejecutar una política óptima o cuasi-óptima conociendo únicamente el orden relativo de acciones en los estados de su trayectoria, manteniendo valores arbitrarios o nulos en estados inalcanzables. Por ello, la suboptimalidad de la política $V^*(s_0) - V^{\pi}(s_0)$ es la métrica de control rectora.

---

## 6. Validación del Entorno

Para verificar de forma empírica la exactitud del cálculo de Programación Dinámica y descartar cualquier discrepancia entre el modelo de transición teórico y el simulador de eventos discretos, se ejecutó un protocolo de simulación a gran escala.

Se simularon {{val_total_partidas}} partidas completas bajo la política óptima $\pi^*$ divididas en {{val_num_lotes}} lotes independientes de {{val_partidas_lote}} partidas (semillas {{val_semillas_rango}}). El retorno descontado empírico obtenido en el conjunto de partidas arrojó los siguientes estadísticos:

- **Media combinada observada:** $\bar{G} = {{val_media_retorno}}$
- **Error estándar combinado (pooled SE):** $SE = {{val_se_combinado}}$
- **Intervalo de confianza al 95% combinado:** $[{{val_ic95_inf}}; {{val_ic95_sup}}]$
- **Estadístico $z$ global:** $z = {{val_z_global}}$ (frente al umbral crítico $|z| < {{z_critico_95}}$)
- **Lotes individuales fuera del IC 95%:** {{val_lotes_fuera_frac}} ({{val_lotes_fuera_pct}}%)

La concordancia entre el valor analítico de Bellman ($V^*(s_0) = {{v_star_s0}}$) y la media simulada ($\bar{G} = {{val_media_retorno}}$) arroja una discrepancia de solo {{val_discrepancia_media_v_star_4dec}} puntos ($z = {{val_z_global_2dec}}$), confirmando la validez matemática del simulador y del módulo de Programación Dinámica. La ocurrencia de {{val_lotes_fuera}} lotes individuales fuera del intervalo sobre 30 repeticiones es coherente con la variabilidad estocástica esperada en muestras finitas de {{val_partidas_lote}} partidas.

### Conciliación Histórica del Intervalo de Confianza
En fases preliminares de la investigación se citó de manera errónea un intervalo de $[{{val_antigua_ic_inf}}; {{val_antigua_ic_sup}}]$ para semillas {{val_antigua_semillas}} debido a un cálculo que utilizó la desviación estándar muestral de las medias ($SE = {{val_antigua_se_inflado}}$) en lugar del error estándar combinado de las {{val_total_partidas}} realizaciones. Al computar el error estándar pooled riguroso ($SE \approx {{val_se_aprox}}$), el intervalo real de las semillas 1000-1029 fue $[{{val_antigua_ic_real_inf}}; {{val_antigua_ic_real_sup}}]$ ($z = {{val_antigua_z}}$), conteniendo igualmente a $V^*(s_0)$. La validación oficial final fue ratificada sobre las semillas canónicas {{val_semillas_rango}}, reportando $z = {{val_z_global}}$.

*(Consúltese la tabla detallada de los 30 lotes en [tabla_validacion_30lotes.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_validacion_30lotes.csv)).*

---

## 7. Resultados

### Resumen Comparativo de las 40 Corridas Oficiales
La tabla siguiente resume el desempeño final de los cuatro algoritmos evaluados (media y desviación estándar entre las 10 semillas independientes):

| Algoritmo | Tasa Salida Final (%) | Recompensa Media Final | Subopt $V^*(s_0)$ Final | Capturas Últimos 1k | Episodio Salida $\ge 90\%$ | Episodio Subopt $< 5$ | RMSE $V$ Pond Final | Tiempo Cómputo (s) |
|---|---|---|---|---|---|---|---|---|
| **Q-Learning** | {{ql_salida_mean}} $\pm$ {{ql_salida_std}} | {{ql_rec_mean}} $\pm$ {{ql_rec_std}} | {{ql_subopt_mean}} $\pm$ {{ql_subopt_std}} | {{ql_caps_ult1k_mean}} $\pm$ {{ql_caps_ult1k_std}} | {{ql_ep90_mean}} $\pm$ {{ql_ep90_std}} | {{ql_ep_sub5_mean}} ({{ql_ep_sub5_frac}} sem) | {{ql_rmse_pond_mean}} $\pm$ {{ql_rmse_pond_std}} | {{ql_tiempo_mean}} $\pm$ {{ql_tiempo_std}} |
| **SARSA** | {{sarsa_salida_mean}} $\pm$ {{sarsa_salida_std}} | {{sarsa_rec_mean}} $\pm$ {{sarsa_rec_std}} | {{sarsa_subopt_mean}} $\pm$ {{sarsa_subopt_std}} | {{sarsa_caps_ult1k_mean}} $\pm$ {{sarsa_caps_ult1k_std}} | {{sarsa_ep90_mean}} $\pm$ {{sarsa_ep90_std}} | {{sarsa_ep_sub5_mean}} ({{sarsa_ep_sub5_frac}} sem) | {{sarsa_rmse_pond_mean}} $\pm$ {{sarsa_rmse_pond_std}} | {{sarsa_tiempo_mean}} $\pm$ {{sarsa_tiempo_std}} |
| **Monte Carlo** | {{mc_salida_mean}} $\pm$ {{mc_salida_std}} | {{mc_rec_mean}} $\pm$ {{mc_rec_std}} | {{mc_subopt_mean}} $\pm$ {{mc_subopt_std}} | {{mc_caps_ult1k_mean}} $\pm$ {{mc_caps_ult1k_std}} | {{mc_ep90_mean}} $\pm$ {{mc_ep90_std}} | No alcanzado ({{mc_ep_sub5_frac}}) | {{mc_rmse_pond_mean}} $\pm$ {{mc_rmse_pond_std}} | {{mc_tiempo_mean}} $\pm$ {{mc_tiempo_std}} |
| **TD(0)** | N/A | N/A | N/A | {{td0_caps_ult1k_mean}} $\pm$ {{td0_caps_ult1k_std}} | N/A | N/A | {{td0_rmse_pond_mean}} $\pm$ {{td0_rmse_pond_std}} | {{td0_tiempo_mean}} $\pm$ {{td0_tiempo_std}} |

*(Consúltese el volcado completo corrida por corrida en [tabla_resumen_40_corridas.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_resumen_40_corridas.csv) y el resumen en [tabla_comparativa_algoritmos.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_comparativa_algoritmos.csv)).*

El número total de corridas de control (Q-Learning, SARSA y Monte Carlo) con tasa de salida final inferior al 90% fue de {{corridas_salida_menor_90}} sobre 30 (100% de éxito en convergencia básica).

### Curvas de Evaluación y Capturas
![Curvas de Evaluación Superpuestas](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig1_curvas_evaluacion.png)
*Figura 1: Tasa de salida, recompensa media y suboptimalidad en el estado inicial a lo largo de {{episodios_totales}} episodios para Q-Learning, SARSA y Monte Carlo (media y banda $\pm 1$ desviación estándar entre 10 semillas).*

![Capturas en Entrenamiento](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig2_capturas_entrenamiento.png)
*Figura 2: Número de capturas por ventana deslizante de 1000 episodios durante el entrenamiento. Se observa la reducción sostenida en SARSA frente a Q-Learning.*

![Calendario Epsilon](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig3_epsilon_calendario_b.png)
*Figura 3: Calendario de decaimiento exponencial de exploración residual $\varepsilon$ con cota mínima alcanzada en el episodio {{eps_ep_decay}}.*

### Snapshots de Política y Dinámica Espacial
![Snapshots de Política y Valor](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig4_snapshots_politica_valor.png)
*Figura 4: Evolución espacial de la función valor $V(s)$ y política greedy en episodios 1, 100, 1000, 5000 y final para una semilla representativa.*

![Cambios de Acción Greedy](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig5_cambios_accion_greedy.png)
*Figura 5: Porcentaje de estados cuya acción codiciosa cambia entre snapshots temporales sucesivos.*

### Evidencia Estadística de Giros y Test de Kolmogorov-Smirnov
A partir de la simulación de 1000 partidas deterministas ($\varepsilon = 0$, semillas de entorno 0 a 999) evaluadas sobre cada una de las 10 semillas oficiales de cada algoritmo (31 000 partidas totales, incluyendo $\pi^*$), se obtuvo la siguiente evidencia cuantitativa:

| Algoritmo | Pasos Medios | Giros Medios | Paso Primer Giro | Dist. Gato Primer Giro | Tasa Salida (%) | Capturas (por 1k partidas) |
|---|---|---|---|---|---|---|
| **$\pi^*$ DP (Ref)** | {{dp_evid_pasos_mean}} $\pm$ {{dp_evid_pasos_std}} | {{dp_evid_giros_mean}} $\pm$ {{dp_evid_giros_std}} | {{dp_evid_pgiro_mean}} $\pm$ {{dp_evid_pgiro_std}} | {{dp_evid_dgiro_mean}} $\pm$ {{dp_evid_dgiro_std}} | {{dp_evid_salida_mean}} $\pm$ {{dp_evid_salida_std}} | {{dp_evid_caps_mean}} $\pm$ {{dp_evid_caps_std}} |
| **Q-Learning** | {{ql_evid_pasos_mean}} $\pm$ {{ql_evid_pasos_std}} | {{ql_evid_giros_mean}} $\pm$ {{ql_evid_giros_std}} | {{ql_evid_pgiro_mean}} $\pm$ {{ql_evid_pgiro_std}} | {{ql_evid_dgiro_mean}} $\pm$ {{ql_evid_dgiro_std}} | {{ql_evid_salida_mean}} $\pm$ {{ql_evid_salida_std}} | {{ql_evid_caps_mean}} $\pm$ {{ql_evid_caps_std}} |
| **SARSA** | {{sarsa_evid_pasos_mean}} $\pm$ {{sarsa_evid_pasos_std}} | {{sarsa_evid_giros_mean}} $\pm$ {{sarsa_evid_giros_std}} | {{sarsa_evid_pgiro_mean}} $\pm$ {{sarsa_evid_pgiro_std}} | {{sarsa_evid_dgiro_mean}} $\pm$ {{sarsa_evid_dgiro_std}} | {{sarsa_evid_salida_mean}} $\pm$ {{sarsa_evid_salida_std}} | {{sarsa_evid_caps_mean}} $\pm$ {{sarsa_evid_caps_std}} |
| **Monte Carlo** | {{mc_evid_pasos_mean}} $\pm$ {{mc_evid_pasos_std}} | {{mc_evid_giros_mean}} $\pm$ {{mc_evid_giros_std}} | {{mc_evid_pgiro_mean}} $\pm$ {{mc_evid_pgiro_std}} | {{mc_evid_dgiro_mean}} $\pm$ {{mc_evid_dgiro_std}} | {{mc_evid_salida_mean}} $\pm$ {{mc_evid_salida_std}} | {{mc_evid_caps_mean}} $\pm$ {{mc_evid_caps_std}} |

*(Consúltese el archivo completo en [tabla_evidencia_giros_10_semillas.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_evidencia_giros_10_semillas.csv)).*

El contraste bidimensional de bondad de ajuste de **Kolmogorov-Smirnov** entre las distribuciones de giro de cada algoritmo y la referencia $\pi^*$ arrojó:
- **Q-Learning vs. $\pi^*$:** Distancia al gato: $D = {{ks_ql_d_cat}}$ ($p < 10^{-100}$); Distancia a la salida: $D = {{ks_ql_d_sal}}$ ($p < 10^{-100}$). Capturas deterministas: {{ks_ql_caps_greedy}} de 1000.
- **SARSA vs. $\pi^*$:** Distancia al gato: $D = {{ks_sarsa_d_cat}}$ ($p = {{ks_sarsa_p_cat}}$); Distancia a la salida: $D = {{ks_sarsa_d_sal}}$ ($p = {{ks_sarsa_p_sal}}$). Capturas deterministas: {{ks_sarsa_caps_greedy}} de 1000.
- **Monte Carlo vs. $\pi^*$:** Distancia al gato: $D = {{ks_mc_d_cat}}$ ($p < 10^{-100}$); Distancia a la salida: $D = {{ks_mc_d_sal}}$ ($p < 10^{-100}$). Capturas deterministas: {{ks_mc_caps_greedy}} de 1000.

![Giros y Distancia al Gato](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig6_giros_y_distancia_gato.png)
*Figura 6: Distribución empírica de distancias al gato y a la salida en el instante del primer giro.*

### Cobertura y Discrepancia Espacial
![Discrepancia Espacial frente a Bellman](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig7_discrepancia_politica_vs_dp.png)
*Figura 7: Desglose de concordancia de acción frente a $\pi^*$ y cobertura del espacio de estados.*

El análisis de la Figura 7 revela que la concordancia espacial global sobre los {{num_estados}} estados es baja para todos los algoritmos: {{conc_global_ql_pct}}% en Q-Learning y {{conc_global_sarsa_pct}}% en SARSA. No obstante, al condicionar sobre los **estados efectivamente visitados durante el entrenamiento**, la concordancia simple asciende a {{conc_visit_ql_pct}}% en Q-Learning y {{conc_visit_sarsa_pct}}% en SARSA. Ponderada por la frecuencia real de visitas, la fidelidad alcanza {{conc_pond_ql_pct}}% (QL) y {{conc_pond_sarsa_pct}}% (SARSA), y al considerar acciones casi equivalentes ($\Delta Q^* < {{delta_q_casi_eq}}$), sube a {{casieq_pond_ql_pct}}% y {{casieq_pond_sarsa_pct}}% respectivamente. La cobertura de estados explorados fue de {{cobertura_ql_pct}}% para Q-Learning, {{cobertura_sarsa_pct}}% para SARSA y {{cobertura_mc_pct}}% para Monte Carlo.

### Dispersión entre Semillas y Convergencia
![Boxplot de Suboptimalidad y Capturas](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig8_boxplot_subopt_y_capturas.png)
*Figura 8: Boxplots de distribución entre las 10 semillas de suboptimalidad final y capturas acumuladas.*

![Barras Episodio al 90%](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig9_barras_episodio_90pct.png)
*Figura 9: Episodio en que cada algoritmo alcanza por primera vez la cota sostenida del 90% de éxito.*

### Evaluación Pasiva de TD(0)
![Error de TD(0)](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe/figuras/fig10_td0_error_v.png)
*Figura 10: Evolución del error RMSE ponderado de TD(0) evaluando la función valor $V^{\pi}$ de una política prefijada.*

TD(0) no ejecuta control ni aprende política activa; su función valor converge con un RMSE ponderado final de ${{td0_rmse_pond_mean}} \pm {{td0_rmse_pond_std}}$ y norma infinito final de ${{td0_norm_inf_mean}} \pm {{td0_norm_inf_std}}$.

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
| **SARSA más seguro en entrenamiento** | La actualización *on-policy* promedia sobre la política $\varepsilon$-soft real, reconociendo el riesgo de captura si una acción exploratoria desvía al agente hacia el gato. | SARSA sufre {{sarsa_caps_tot_mean}} capturas totales frente a {{ql_caps_tot_mean}} en Q-Learning (reducción del {{reduccion_capturas_sarsa_pct}}%, $U = {{h2_u_cap}}$, $p = {{h2_p_cap}}$, Cliff's $d = {{h2_d_cap}}$). |
| **Q-Learning gira tarde y cerca del gato sin capturas codiciosas** | La actualización *off-policy* asume ejecución determinista óptima futura; aprende una sincronización milimétrica viable en determinismo pero letal ante ruido exploratorio. | Distancia media al gato en el primer giro: {{ql_evid_dgiro_mean}} casillas vs. {{dp_evid_dgiro_mean}} de $\pi^*$ ($D = {{ks_ql_d_cat}}$), logrando {{ks_ql_caps_greedy}} capturas en 1000 partidas codiciosas (100% éxito). |
| **Monte Carlo aprende antes a salir pero optimiza peor** | Las actualizaciones basadas en episodios completos conectan rápidamente trayectorias de meta, pero la varianza de retornos y el tamaño de paso $1/N$ congelan valores subóptimos. | Supera el 90% de salida en el episodio {{mc_ep90_mean}} vs. {{ql_ep90_mean}} de Q-Learning, pero su suboptimalidad final es muy pobre ({{mc_subopt_mean}} vs. {{ql_subopt_mean}}; 0/10 semillas logran $subopt < 5$). |
| **SARSA vs. Q-Learning (Suboptimalidad)** | Ventaja consistente de SARSA sobre Q-Learning en suboptimalidad final tanto en régimen estándar como de baja exploración. | $subopt = {{sarsa_subopt_mean}}$ vs. ${{ql_subopt_mean}}$ ($\varepsilon = {{eps_min_2dec}}$) y ${{extra_sarsa_10sem_mean}}$ vs. ${{extra_ql_subopt_mean}}$ ($\varepsilon = {{eps_min_extra}}$). Veredicto formal: **Ventaja robusta, mecanismo no demostrado**. |
| **Subestimación generalizada en $s_0$** | La penalización de paso ($-1$) acumulada y el horizonte finito (100 pasos) deprimen los valores de las tablas inicializadas en cero; no hay sobreestimación. | Sesgo relevante $\max_a Q(s_0, a) - V^*(s_0)$: Q-Learning ${{sesgo_ql_s0_mean}} \pm {{sesgo_ql_s0_std}}$ (elige DERECHA en 10/10); SARSA ${{sesgo_sarsa_s0_mean}} \pm {{sesgo_sarsa_s0_std}}$ (GIRAR en 7/10, DERECHA en 3/10). |

*(Consúltese el archivo en [tabla_causa_evidencia.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_causa_evidencia.csv)).*

### Diagnóstico del Veredicto SARSA vs. Q-Learning
El análisis inicial postulaba que la ventaja de SARSA procedía de la sobreestimación del operador $\max$ en Q-Learning. Los datos refutan esta hipótesis de manera concluyente:
1. **Ausencia de sobreestimación:** Tanto Q-Learning como SARSA subestiman severamente el valor $V^*(s_0) = {{v_star_s0_2dec}}$, registrando valores medios aprendidos de ${{sesgo_ql_s0_mean}}$ y ${{sesgo_sarsa_s0_mean}}$ respectivamente.
2. **Selección de acción en $s_0$:** Q-Learning elige de forma unánime (10/10 semillas) la acción subóptima DERECHA ($Q^*(s_0, \text{DERECHA}) = {{q_star_s0_der_3dec}}$ vs. $V^* = {{q_star_s0_girar_3dec}}$), incurriendo en una pérdida inmediata de $\Delta Q^* = {{delta_q_opt_segunda_4dec}}$ puntos. SARSA preserva la acción óptima GIRAR en 7 de 10 semillas y elige DERECHA en 3 de 10.
3. **Correlación de Spearman débil:** La correlación entre capturas totales de entrenamiento y suboptimalidad final en Q-Learning es solo marginal ($\rho = {{spearman_ql_rho}}$, $p = {{spearman_ql_p}}$), situándose en el rango no concluyente ($p \in [{{p_no_concl_inf}}, {{p_no_concl_sup}}]$). En SARSA es nula ($\rho = {{spearman_sarsa_rho}}$, $p = {{spearman_sarsa_p}}$).
4. **Persistencia con baja exploración ($\varepsilon_{\min} = {{eps_min_extra}}$):** En el experimento no oficial de control con $\varepsilon_{\min} = {{eps_min_extra}}$, SARSA mantuvo menor suboptimalidad que Q-Learning ({{extra_sarsa_10sem_mean}} vs. {{extra_ql_subopt_mean}}, $U = {{extra_mannwhitney_u}}$, $p = {{extra_mannwhitney_p}}$, Cliff's $d = {{extra_cliffs_delta}}$).

Por tanto, se concluye formalmente que existe una **ventaja robusta a favor de SARSA**, pero el **mecanismo causal permanece no demostrado**, requiriéndose experimentos de aislamiento analítico adicionales.

*(Consúltese el análisis en [tabla_sesgo_s0.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_sesgo_s0.csv) y [tabla_experimento_extra_eps001.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_experimento_extra_eps001.csv)).*

---

## 9. Las Cinco Hipótesis Originales

Se contrastan formalmente las cinco hipótesis de investigación preestablecidas empleando la prueba no paramétrica de **Mann-Whitney $U$**, corrección de **Bonferroni** para comparaciones múltiples ($m = {{bonferroni_m}}$ contrastes primarios, $\alpha_{\text{bonf}} = {{bonferroni_alpha}}$), y el tamaño del efecto no paramétrico **Cliff's $\delta$**:

| Hipótesis | Métricas Medidas (10 semillas) | Mann-Whitney $U$ & Bonferroni | Cliff's $\delta$ | Veredicto Formal |
|---|---|---|---|---|
| **H1:** Q-Learning logra mayor recompensa final que SARSA pero con más capturas. | Recompensa: QL={{ql_rec_mean}} $\pm$ {{ql_rec_std}} vs. SARSA={{sarsa_rec_mean}} $\pm$ {{sarsa_rec_std}}. Capturas ult 1k: QL={{ql_caps_ult1k_mean}} $\pm$ {{ql_caps_ult1k_std}} vs. SARSA={{sarsa_caps_ult1k_mean}} $\pm$ {{sarsa_caps_ult1k_std}}. | Rec: $U = {{h1_u_rec}}$, $p = {{h1_p_rec}}$ ($p_{\text{bonf}} = {{h1_p_bonf_rec}}$). Caps: $U = {{h1_u_cap}}$, $p = {{h1_p_cap}}$ ($p_{\text{bonf}} = {{h1_p_bonf_cap}}$). | Rec: $d = {{h1_d_rec}}$ \| Caps: $d = {{h1_d_cap}}$ | **Parcial / No concluyente** (Recompensa no concluyente con $p = {{h1_p_rec}}$; Capturas confirmadas). |
| **H2:** SARSA es más seguro en entrenamiento, aunque converge algo más lento. | Capturas totales: SARSA={{sarsa_caps_tot_mean}} $\pm$ {{sarsa_caps_tot_std}} vs. QL={{ql_caps_tot_mean}} $\pm$ {{ql_caps_tot_std}}. Ep 90%: SARSA={{sarsa_ep90_mean}} $\pm$ {{sarsa_ep90_std}} vs. QL={{ql_ep90_mean}} $\pm$ {{ql_ep90_std}}. | Seguridad: $U = {{h2_u_cap}}$, $p = {{h2_p_cap}}$ ($p_{\text{bonf}} = {{h2_p_bonf_cap}}$). Velocidad: $U = {{h2_u_vel}}$, $p = {{h2_p_vel}}$ ($p_{\text{bonf}} = {{h2_p_bonf_vel}}$). | Seguridad: $d = {{h2_d_cap}}$ \| Velocidad: $d = {{h2_d_vel}}$ | **Parcial** (Seguridad confirmada; Refutada en lentitud: SARSA no converge más lento). |
| **H3:** MC tiene más varianza y aprende más lento. | Subopt final: MC={{mc_subopt_mean}} $\pm$ {{mc_subopt_std}} vs. SARSA={{sarsa_subopt_mean}} $\pm$ {{sarsa_subopt_std}}. Subopt $< 5$: MC {{mc_ep_sub5_frac}} vs. SARSA {{sarsa_ep_sub5_frac}}. Varianza rec: MC={{mc_rec_var}} vs. SARSA={{sarsa_rec_var}}. | $U = {{h3_u}}$, $p = {{h3_p}}$ ($p_{\text{bonf}} = {{h3_p_bonf}}$). | $d = {{h3_d}}$ (efecto máximo). | **Confirmada** |
| **H4:** TD(0) no aprende política: solo se mide su error de V. | Tasa de salida / control: N/A (sin operador de control $\max$). RMSE pond final vs. Bellman: {{td0_rmse_pond_mean}} $\pm$ {{td0_rmse_pond_std}}. | N/A (Algoritmo de predicción pasiva por formulación matemática). | N/A | **Confirmada** (por formulación y evidencia empírica). |
| **H5:** Los tabulares se degradan al crecer el espacio de estados. | Espacio evaluado: {{num_estados}} estados (7x7). Cobertura visitada: {{cobertura_sarsa_pct}}% de estados únicos. | No evaluable aún (requiere contrastar empíricamente con cuadrículas mayores y aproximadores). | N/A | **No evaluable aún** |

*(Consúltese el archivo en [tabla_hipotesis_bonferroni.csv](file:///c:/Users/raque/OneDrive/Documentos/AprendizajeRefuerzoProy/informe_final/tablas/tabla_hipotesis_bonferroni.csv)).*

---

## 10. Limitaciones del Estudio

1. **Un solo nivel evaluado:** Los experimentos se ejecutaron sobre la cuadrícula canónica {{tamano_tablero_desc}} ({{num_estados}} estados). No se incluyeron tableros mayores ($15 \times 15$, $30 \times 30$), lo que impidió contrastar formalmente la degradación por dimensión de estado (H5).
2. **Descarte del nivel difícil:** El barrido paramétrico preliminar demostró que reducir la probabilidad de movimiento aleatorio del gato de $p = {{prob_gato_aleatorio}}$ a $p = {{prob_gato_dificil_descartado}}$ no endureció el juego para la política óptima $\pi^*$ (su retorno esperado permaneció invariante al existir corredores de evasión protegidos), descartándose un segundo nivel por falta de diferenciación.
3. **Discrepancia en el horizonte temporal:** El cálculo analítico de Bellman resuelve un MDP de horizonte infinito descontado ($\gamma = {{gamma_2dec}}$), mientras que el simulador ejecuta episodios con truncamiento determinista a {{horizonte_max}} pasos. Aunque el factor de descuento atenúa el residuo tras 100 pasos ($\gamma^{100} \approx {{residuo_descuento_100pasos}}$), existe una leve discrepancia intrínseca.
4. **Variabilidad muestral en validación:** En la validación de $V^*(s_0)$, {{val_lotes_fuera_frac}} lotes finitos de {{val_partidas_lote}} partidas cayeron fuera del intervalo de confianza al 95%, lo cual es estadísticamente compatible con el error tipo I nominal ({{pct_lotes_fuera_teorico}}%), pero refleja la naturaleza ruidosa del perseguidor estocástico.
5. **Comportamiento ideal de $\pi^*$:** En {{val_partidas_lote}} partidas simuladas, la política óptima $\pi^*$ no sufrió ninguna captura ({{tasa_capturas_pi_star_pct}}%). Esto limita la posibilidad de evaluar tácticas de recuperación de errores en regímenes extremos.
6. **Baja cobertura del espacio de estados:** A lo largo de {{episodios_totales}} episodios, Q-Learning y SARSA visitaron únicamente el {{cobertura_ql_pct}}% y {{cobertura_sarsa_pct}}% del espacio de estados respectivamente ({{cobertura_mc_pct}}% en Monte Carlo), permaneciendo el resto de la tabla en sus valores iniciales nulos.
7. **Ilustraciones de una sola semilla:** Las animaciones visuales corresponden a una única semilla representativa (la más cercana a la mediana de suboptimalidad), por lo que poseen valor meramente explicativo y no probatorio.
8. **Alta tasa de aleatoriedad del perseguidor:** El movimiento del gato con un {{prob_gato_aleatorio_pct}}% de pasos aleatorios amortigua la presión de captura, permitiendo a los agentes sobrevivir en casillas cercanas durante maniobras de riesgo.

---

## 11. Conclusiones y Trabajo Futuro

### Conclusiones Principales
1. **SARSA es el algoritmo de control superior en el entorno:** Combina una reducción drástica de capturas en entrenamiento ({{reduccion_capturas_sarsa_pct}}% menos que Q-Learning) con una convergencia a políticas más cercanas a la solución analítica de Bellman ($subopt = {{sarsa_subopt_mean}}$ frente a ${{ql_subopt_mean}}$). Su naturaleza *on-policy* modela fielmente las consecuencias de la exploración estocástica.
2. **Q-Learning asume riesgos que no paga en determinismo:** Su política codiciosa determinista logra un 100% de éxito evadiendo al gato a escasa distancia (distancia media {{ql_evid_dgiro_mean}} casillas frente a {{dp_evid_dgiro_mean}} de $\pi^*$). Sin embargo, su incapacidad de reconocer la fragilidad ante el ruido exploratorio penaliza su desempeño durante el aprendizaje.
3. **Monte Carlo es ineficiente para el ajuste fino:** Aunque descubre rápidamente trayectorias de éxito inicial (episodio {{mc_ep90_mean}} al 90%), la alta varianza del retorno de episodio completo y el decaimiento $1/N$ degradan su precisión asintótica ($subopt = {{mc_subopt_mean}}$).
4. **Subestimación generalizada:** Ningún algoritmo tabular exhibió sesgo de sobreestimación en el estado inicial; todos subestimaron $V^*(s_0)$ debido a la penalización por paso y al truncamiento de episodios.

### Trabajo Futuro
- **Aproximación de Funciones Profunda (DQN, Double DQN, Dueling DQN):** Extender la comparación a tableros $15 \times 15$ y $30 \times 30$ para contrastar formalmente la hipótesis H5 y mitigar la baja cobertura tabular.
- **Percepción Parcial (POMDP):** Introducir niebla de guerra (*fog of war*) para simular incertidumbre sensorial sobre la posición exacta del perseguidor.
- **Jerarquías de Acción y Opciones:** Modelar el giro de paredes como una macro-acción (*option*) con temporizador explícito en un marco de refuerzo jerárquico.

---

## 12. Cómo Reproducir

### Requisitos del Sistema
- Python {{python_version}} o superior (compatible con entornos Anaconda / CPython estándar en Windows, Linux y macOS).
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
   *Salida esperada:* `Hash: {{hash_sha256}}`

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
- **Por corrida individual (30 000 episodios):** Q-Learning: ${{ql_tiempo_mean}} \pm {{ql_tiempo_std}}$ s; SARSA: ${{sarsa_tiempo_mean}} \pm {{sarsa_tiempo_std}}$ s; Monte Carlo: ${{mc_tiempo_mean}} \pm {{mc_tiempo_std}}$ s; TD(0): ${{td0_tiempo_mean}} \pm {{td0_tiempo_std}}$ s.
- **Tiempos puros de simulación sin evaluación (benchmarking):** Q-Learning: {{tiempo_medir30k_ql}} s; SARSA: {{tiempo_medir30k_sarsa}} s; Monte Carlo: {{tiempo_medir30k_mc}} s; TD(0): {{tiempo_medir30k_td0}} s.
- **Tiempo total del lote paralelo oficial de 40 corridas (9 procesos CPU):** {{batch_paralelo_tiempo_min}} minutos y {{batch_paralelo_tiempo_seg}} segundos ($\approx {{batch_paralelo_tiempo_total_seg}}$ s).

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
1. **Verificación de hash en `config.json`:** Se identificó que las corridas seed0 y seed1 de Q-Learning y SARSA carecían de algunos campos serializados en su `config.json`. Se actualizó el verificador para validar de forma exhaustiva el campo `hash_sha256` dentro de cada archivo, garantizando la consistencia canónica `{{hash_sha256_corto}}...`.
2. **Métricas en entrenamiento vs. evaluación de Monte Carlo:** Se aclaró la aparente discrepancia entre el {{tasa_salida_mc_entreno}}% de tasa de salida en entrenamiento y el 100% en evaluación greedy. Se determinó que se trataba de dos regímenes distintos: el primero sujeto a exploración $\varepsilon = {{eps_min_2dec}}$ y el segundo a política codiciosa pura ($\varepsilon = 0$).
3. **Cálculo del Intervalo de Confianza de $V^*(s_0)$:** Se corrigió un error conceptual en el cálculo del error estándar en fases iniciales ($SE = {{val_antigua_se_inflado}}$), reemplazándolo por el error estándar combinado pooled ($SE = {{val_se_combinado}}$) derivado de las {{val_total_partidas}} partidas independientes.
4. **Desglose de concordancia espacial (Figura 7):** Se aclaró la aparente contradicción entre la concordancia espacial del {{cobertura_ql_pct}}% (calculada sobre los {{num_estados}} estados teóricos) y la concordancia superior al 60% (calculada sobre la distribución de soporte de visitas reales).
5. **Diagnóstico de sesgo en $s_0$:** Se reformuló la hipótesis de sobreestimación al comprobar que ambos algoritmos subestiman $V^*(s_0)$ en magnitudes de ${{sesgo_ql_s0_mean}}$ y ${{sesgo_sarsa_s0_mean}}$ respectivamente.
6. **Veredicto SARSA vs. Q-Learning:** Se formalizó la calificación de "ventaja robusta, mecanismo no demostrado", descartando afirmaciones causales no sostenidas por correlaciones estadísticas firmes.
7. **Reconciliación en experimento $\varepsilon = {{eps_min_extra}}$:** Se reconcilió la cifra de suboptimalidad de {{extra_sarsa_9sem_mean}} (correspondiente al promedio de las primeras 9 semillas) con el promedio final de las 10 semillas ({{extra_sarsa_10sem_mean}}).
8. **Corrección en generación de GIFs:** Se solucionó el error de cuantización RGBA en Pillow mediante conversión previa a modo RGB con cuantización de corte mediano (MEDIANCUT) y se eliminaron glifos no ASCII incompatibles con fuentes básicas del sistema.

### Tabla Completa de las 40 Corridas Oficiales
A continuación se presenta la tabla exhaustiva con los resultados de las 40 ejecuciones registradas en `resultados/nivel0/`:

{{tabla_40_corridas_md}}

---
*Fin del Informe Técnico Oficial - Proyecto de Aprendizaje por Refuerzo (Fase 10).*

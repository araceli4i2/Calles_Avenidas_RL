# Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico "Calles y Avenidas"

**Autor:** Equipo de Investigación en Aprendizaje por Refuerzo  
**Fecha:** 28 de noviembre de 2026  
**Entorno Canónico:** Calles y Avenidas (Hash SHA256: `{{hash_sha256}}`)  
**Escenarios Evaluados:** `n0-30k` (`resultados/nivel0`), `n0-60k` (`resultados/nivel0_60k`), `n1-60k` (`resultados/nivel1`), y `nivel2` (solo referencia analítica DP)  
**Tags del Repositorio:** `piloto-v1`, `oficial-v1`, `oficial-v2`, `oficial-v3`, `oficial-v3-analisis`, `oficial-v4a`, `oficial-v4b`, `informe-final-v1`, `informe-final-v2`, `informe-final-v3`  

---

## 1. Resumen

Este informe presenta la evaluación experimental de cuatro algoritmos de aprendizaje por refuerzo libre de modelo (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) frente a la solución exacta de Programación Dinámica (Value Iteration de Bellman) en el entorno estocástico *Calles y Avenidas*. La investigación abarca tres escenarios experimentales completos de aprendizaje: **Nivel 0 a 30 000 episodios** (`n0-30k`, {{estados_nivel0}} estados, {{acciones_nivel0}} acciones), **Nivel 0 a 60 000 episodios** (`n0-60k`), y **Nivel 1 a 60 000 episodios** (`n1-60k`, {{estados_nivel1}} estados con túnel ortogonal, {{acciones_nivel1}} acciones), complementados con la solución exacta de Programación Dinámica para **Nivel 2** ({{estados_nivel2}} estados con túnel diagonal, {{acciones_nivel2}} acciones).

### Conclusiones Principales Permitidas por la Evidencia Experimental:
1. **Seguridad en entrenamiento:** SARSA sufre significativamente menos capturas durante el entrenamiento que Q-Learning en los tres escenarios evaluados. Bajo la prueba bilateral de Mann-Whitney con corrección de Bonferroni ($m = {{bonferroni_m6}}$, $\alpha_{\text{bonf}} = {{alpha_bonferroni_m6}}$), la reducción de capturas en los últimos 1 000 episodios es concluyente y de efecto máximo: en `n0-30k` ({{sarsa_n0_30k_caps_mean}} frente a {{ql_n0_30k_caps_mean}}, $p_{\text{bonf}} = {{mw_n0_30k_caps_p_bonf}}$, Cliff's $d = {{mw_n0_30k_caps_d}}$), en `n0-60k` ({{sarsa_n0_60k_caps_mean}} frente a {{ql_n0_60k_caps_mean}}, $p_{\text{bonf}} = {{mw_n0_60k_caps_p_bonf}}$, Cliff's $d = {{mw_n0_60k_caps_d}}$) y en `n1-60k` ({{sarsa_n1_60k_caps_mean}} frente a {{ql_n1_60k_caps_mean}}, $p_{\text{bonf}} = {{mw_n1_60k_caps_p_bonf}}$, Cliff's $d = {{mw_n1_60k_caps_d}}$).
2. **Calidad de la política aprendida (suboptimalidad $V^*(s_0) - V^{\pi}(s_0)$):** En Nivel 0 existe una tendencia favorable a SARSA frente a Q-Learning tanto a 30k ({{sarsa_n0_30k_subopt_mean}} $\pm$ {{sarsa_n0_30k_subopt_std}} frente a {{ql_n0_30k_subopt_mean}} $\pm$ {{ql_n0_30k_subopt_std}}, $p_{\text{raw}} = {{mw_n0_30k_subopt_p_raw}}$) como a 60k ({{sarsa_n0_60k_subopt_mean}} $\pm$ {{sarsa_n0_60k_subopt_std}} frente a {{ql_n0_60k_subopt_mean}} $\pm$ {{ql_n0_60k_subopt_std}}, $p_{\text{raw}} = {{mw_n0_60k_subopt_p_raw}}$), pero ambos contrastes resultan **no concluyentes** tras aplicar la corrección de Bonferroni ($p_{\text{bonf}} = {{mw_n0_30k_subopt_p_bonf}}$ en 30k y $p_{\text{bonf}} = {{mw_n0_60k_subopt_p_bonf}}$ en 60k, situándose este último en la franja marginal de tendencia). En Nivel 1 a 60k, el contraste formal es igualmente no concluyente ($p_{\text{bonf}} = {{mw_n1_60k_subopt_p_bonf}}$) y la distribución de SARSA es marcadamente **bimodal**: 4 de 10 semillas (Grupo A) convergen a políticas de alta calidad con uso del túnel (mediana {{sarsa_n1_grupo_a_mediana}}, rango [{{sarsa_n1_grupo_a_min}}, {{sarsa_n1_grupo_a_max}}]), mientras que 6 de 10 semillas (Grupo B) quedan atrapadas en un patrón de giro local en $s_0$ (mediana {{sarsa_n1_grupo_b_mediana}}, rango [{{sarsa_n1_grupo_b_min}}, {{sarsa_n1_grupo_b_max}}]), arrojando para SARSA N1 una mediana global de {{sarsa_n1_global_mediana}} (rango [{{sarsa_n1_global_min}}, {{sarsa_n1_global_max}}], media {{sarsa_n1_global_media}} $\pm$ {{sarsa_n1_global_std}}), frente a Q-Learning N1 con mediana {{ql_n1_global_mediana}} (rango [{{ql_n1_global_min}}, {{ql_n1_global_max}}], media {{ql_n1_60k_subopt_mean}} $\pm$ {{ql_n1_60k_subopt_std}}).
3. **Desempeño asintótico de Monte Carlo:** Monte Carlo de primera visita queda sistemáticamente alejado del óptimo analítico en todos los escenarios ($subopt \approx 20-23$: {{mc_subopt_n0_30k_mean}} $\pm$ {{mc_subopt_n0_30k_std}} en `n0-30k`, {{mc_subopt_n0_60k_mean}} $\pm$ {{mc_subopt_n0_60k_std}} en `n0-60k`, y {{mc_subopt_n1_60k_mean}} $\pm$ {{mc_subopt_n1_60k_std}} en `n1-60k`); el mecanismo causal exacto de este estancamiento permanece no demostrado empíricamente.
4. **Hipótesis H5:** No resulta evaluable limpiamente entre niveles debido a la presencia de factores confundidos (**tamaño + túnel confundidos**); el Nivel 2 se incorpora exclusivamente como cota teórica de Programación Dinámica.
5. **Concordancia ponderada con máscara con $\pi^*$:** Se reporta estrictamente mediante la **concordancia ponderada con máscara** (QL: {{ql_conc_pond_mask}}%, SARSA: {{sarsa_conc_pond_mask}}%, MC: {{mc_conc_pond_mask}}%) junto al criterio de casi equivalencia $\Delta Q^* < 1$ (QL: {{ql_delta_q_menor_1}}%, SARSA: {{sarsa_delta_q_menor_1}}%, MC: {{mc_delta_q_menor_1}}%), descartándose el uso de la concordancia global no enmascarada.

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

El entorno simula una cuadrícula bidimensional de dimensiones {{tamano_tablero_desc}} con dinámica estocástica, obstáculos orientables y túneles de salto.

### Espacio de Estados y Acciones por Nivel
Un estado observable se define de forma general por la tupla:

$$s = \left( (r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd, c_{\text{tunel}} \right)$$

donde $(r_{\text{rat}}, c_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la coordenada del ratón, $(r_{\text{gat}}, c_{\text{gat}}) \in \{0, \dots, 6\}^2$ la coordenada del gato, $m \in \{0, 1\}$ denota el mapa activo (0 para Mapa A, 1 para Mapa B), $cd \in \{0, 1, 2, 3, 4\}$ es el contador de enfriamiento de la acción de giro, y $c_{\text{tunel}}$ representa las cargas disponibles de túnel.

La cardinalidad del espacio de estados y acciones según el nivel es:
- **Nivel 0 (Estándar):** Sin cargas de túnel ($c_{\text{tunel}} = 0$). Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 = {{estados_nivel0}}$ estados. Acciones $|\mathcal{A}| = {{acciones_nivel0}}$ (0: ARRIBA, 1: ABAJO, 2: IZQUIERDA, 3: DERECHA, 4: GIRAR_PAREDES).
- **Nivel 1 (Túneles Ortogonales):** Cargas $c_{\text{tunel}} \in \{0, 1\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 2 = {{estados_nivel1}}$ estados. Acciones $|\mathcal{A}| = {{acciones_nivel1}}$ (acciones 0 a 4 más 4 túneles ortogonales: 5: TÚNEL_ARRIBA, 6: TÚNEL_ABAJO, 7: TÚNEL_IZQUIERDA, 8: TÚNEL_DERECHA con costo de $-5$).
- **Nivel 2 (Túneles Diagonales):** Cargas $c_{\text{tunel}} \in \{0, 1, 2, 3\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 4 = {{estados_nivel2}}$ estados. Acciones $|\mathcal{A}| = {{acciones_nivel2}}$ (acciones 0 a 8 más 4 túneles diagonales: 9: TÚNEL_NO, 10: TÚNEL_NE, 11: TÚNEL_SO, 12: TÚNEL_SE).

### Dinámica de Giro y Cooldown
Al ejecutarse la acción de giro ($a = 4$), el mapa de paredes conmuta instantáneamente ($A \to B$ o $B \to A$), el enfriamiento se establece en $cd = {{cooldown_giro}}$ pasos, y se aplica una penalización inmediata de {{costo_giro_canonico}} puntos. En cada paso ordinario subsiguiente, si $cd > 0$, el contador decrementa en 1 unidad hasta alcanzar 0.

### Comportamiento Estocástico del Perseguidor (Gato)
En cada paso de tiempo, el gato ejecuta un movimiento estocástico:
- Con probabilidad $p = {{prob_gato_canonica}}$ ({{prob_gato_aleatorio_pct}}%): selecciona equiprobablemente una de las casillas contiguas transitables.
- Con probabilidad $1 - p = {{prob_gato_bfs}}$ ({{prob_gato_bfs_pct}}%): sigue la ruta más corta óptima hacia el ratón calculada mediante Breadth-First Search (BFS) sobre el mapa de paredes actualmente activo.

### Estructura de Recompensas
- **Llegada a la meta:** $+{{rec_salida}}$ y finalización inmediata del episodio.
- **Captura por el gato:** ${{rec_captura}}$ y finalización inmediata del episodio.
- **Paso ordinario:** ${{rec_paso}}$ (costo temporal de transición).
- **Choque con pared o borde:** ${{rec_choque}}$ (permanece en la misma casilla).
- **Agotamiento de horizonte:** ${{rec_timeout}}$ (si se alcanzan los {{horizonte_max}} pasos sin salida ni captura).
- **Acción de giro:** Costo de {{costo_giro_canonico}} puntos.

![Mapas A y B del Tablero 7x7](figuras/mapas_7x7.png)
*Figura: Topología de paredes en Mapa A y Mapa B para la cuadrícula 7x7 del juego.*

| Parámetro | Nivel 0 (Estándar) | Nivel 1 (Túneles) | Nivel 2 (Referencia DP) |
|---|---|---|---|
| Dimensiones del Tablero | {{tamano_tablero_desc}} casillas | {{tamano_tablero_desc}} casillas | {{tamano_tablero_desc}} casillas |
| Cardinalidad $|\mathcal{S}|$ | {{estados_nivel0}} estados | {{estados_nivel1}} estados | {{estados_nivel2}} estados |
| Cardinalidad $|\mathcal{A}|$ | {{acciones_nivel0}} acciones | {{acciones_nivel1}} acciones | {{acciones_nivel2}} acciones |
| Coordenada Inicial Ratón | $(0, 0)$ | $(0, 0)$ | $(0, 0)$ |
| Coordenada Inicial Gato | $(1, 5)$ | $(1, 5)$ | $(1, 5)$ |
| Coordenada Salida (Meta) | $(6, 6)$ | $(6, 6)$ | $(6, 6)$ |
| Cooldown de Giro | {{cooldown_giro}} pasos | {{cooldown_giro}} pasos | {{cooldown_giro}} pasos |
| Costo de Giro | {{costo_giro_canonico}} | {{costo_giro_canonico}} | {{costo_giro_canonico}} |
| Dinámica Gato | {{prob_gato_aleatorio_pct}}% aleatorio, {{prob_gato_bfs_pct}}% BFS | {{prob_gato_aleatorio_pct}}% aleatorio, {{prob_gato_bfs_pct}}% BFS | {{prob_gato_aleatorio_pct}}% aleatorio, {{prob_gato_bfs_pct}}% BFS |
| Factor de Descuento $\gamma$ | {{gamma_2dec}} | {{gamma_2dec}} | {{gamma_2dec}} |
| Tasa de Aprendizaje $\alpha$ | {{alpha_1dec}} | {{alpha_1dec}} | {{alpha_1dec}} |

*(Consúltese el archivo de datos tabulares completo en [tabla_reglas_entorno.csv](tablas/tabla_reglas_entorno.csv)).*

---

## 5. Metodología y Protocolos Experimentales

### Solución Exacta de Programación Dinámica (Ground Truth)
Se implementó el algoritmo de *Value Iteration* sobre la formulación matricial completa de transiciones $\mathcal{P}(s' \mid s, a)$, alcanzando convergencia con tolerancia $\|V_{k+1} - V_k\|_{\infty} < {{tolerancia_bellman}}$. La tabla siguiente resume la solución analítica exacta de Bellman por nivel:

| Nivel | Perfil | Estados $|\mathcal{S}|$ | Acciones $|\mathcal{A}|$ | Índice $s_0$ | $V^*(s_0)$ Exacto | Tiempo Cómputo DP (s) |
|---|---|---|---|---|---|---|
| **Nivel 0** | default | {{estados_nivel0}} | {{acciones_nivel0}} | {{s0_idx_nivel0}} | {{v_opt_s0_nivel0}} | {{tiempo_dp_nivel0}} |
| **Nivel 1** | nivel1 | {{estados_nivel1}} | {{acciones_nivel1}} | {{s0_idx_nivel1}} | {{v_opt_s0_nivel1}} | {{tiempo_dp_nivel1}} |
| **Nivel 2** | nivel2 | {{estados_nivel2}} | {{acciones_nivel2}} | {{s0_idx_nivel2}} | {{v_opt_s0_nivel2}} | {{tiempo_dp_nivel2}} |

*(Consúltese [tabla_referencia_dp_niveles.csv](tablas/tabla_referencia_dp_niveles.csv)).*

En Nivel 0, el vector de valores de acción $Q^*(s_0, \cdot)$ obtenido por Bellman es:
- $Q^*(s_0, \text{ARRIBA}) = {{q_star_s0_arriba}}$
- $Q^*(s_0, \text{ABAJO}) = {{q_star_s0_abajo}}$
- $Q^*(s_0, \text{IZQUIERDA}) = {{q_star_s0_izq}}$
- $Q^*(s_0, \text{DERECHA}) = {{q_star_s0_der}}$
- $Q^*(s_0, \text{GIRAR\_PAREDES}) = {{q_star_s0_girar}}$

La acción óptima según Bellman es $a^* = \text{ {{accion_opt_s0_nombre}} }$, aventajando a la segunda mejor opción (DERECHA) por un margen de $\Delta Q^* = {{delta_q_opt_segunda_4dec}}$ puntos.

### Protocolos Experimentales: 30k y 60k
1. **Protocolo 30 000 Episodios (Nivel 0):** Diseñado para evaluar la velocidad de convergencia en el espacio canónico de {{estados_nivel0}} estados. El parámetro de exploración $\varepsilon$ sigue un decaimiento exponencial desde {{eps_inicio_1dec}} hasta {{eps_min_2dec}} a lo largo de {{eps_ep_decay}} episodios ({{eps_ep_decay_pct}}% del total), manteniéndose congelado en $\varepsilon_{\min} = {{eps_min_suelo}}$ durante los últimos 18 000 episodios ({{eps_congelado_pct}}%) para asentar la política codiciosa.
2. **Protocolo 60 000 Episodios (Nivel 0 y Nivel 1):** Diseñado para evaluar el régimen asintótico en {{episodios_totales_60k}} episodios.
   - **Calendario de $\varepsilon$:** El calendario de exploración residual es proporcional ({{eps_ep_decay_pct}}%) por diseño en todos los escenarios (12 000 de 30 000 episodios en 30k, y {{eps_ep_decay_60k}} de {{episodios_totales_60k}} episodios en 60k), manteniendo un {{eps_congelado_pct}}% de episodios congelados en el suelo de exploración $\varepsilon_{\min} = {{eps_min_suelo}}$ para explotación y consolidación de la política codiciosa aprendida.

La métrica rectora de calidad de control es la **suboptimalidad en el estado inicial**:

$$\text{subopt}(s_0) = V^*(s_0) - V^{\pi_{\text{mask}}}(s_0)$$

donde $V^{\pi_{\text{mask}}}(s_0)$ se calcula evaluando exactamente la política greedy con máscara de acciones válidas sobre el operador de transición de Bellman.

---

## 6. Validación del Entorno

Para verificar la exactitud de la solución de Programación Dinámica y descartar discrepancias entre el modelo de transición analítico y el simulador de eventos discretos, se ejecutó una simulación a gran escala en Nivel 0.

Se simularon {{val_total_partidas}} partidas bajo la política óptima $\pi^*$ divididas en {{val_num_lotes}} lotes independientes de {{val_partidas_lote}} partidas (semillas {{val_semillas_rango}}):
- **Media combinada observada:** $\bar{G} = {{val_media_retorno}}$
- **Error estándar combinado (pooled SE):** $SE = {{val_se_combinado}}$
- **Intervalo de confianza al 95% combinado:** $[{{val_ic95_inf}}; {{val_ic95_sup}}]$
- **Estadístico $z$ global:** $z = {{val_z_global}}$ (frente al umbral crítico $|z| < {{z_critico_95}}$)
- **Lotes individuales fuera del IC 95%:** {{val_lotes_fuera_frac}} ({{val_lotes_fuera_pct}}%)

La concordancia entre el valor analítico de Bellman ($V^*(s_0) = {{v_star_s0}}$) y la media simulada ($\bar{G} = {{val_media_retorno}}$) arroja una discrepancia de solo {{val_discrepancia_media_v_star_4dec}} puntos ($z = {{val_z_global_2dec}}$), ratificando la consistencia matemática del simulador.

*(Consúltese la tabla detallada de los 30 lotes en [tabla_validacion_30lotes.csv](tablas/tabla_validacion_30lotes.csv)).*

---

## 7. Resultados Multi-Escenario

### Resumen Comparativo de los Tres Escenarios de Aprendizaje
La tabla siguiente presenta los resultados comparativos entre Q-Learning, SARSA y Monte Carlo a lo largo de los tres escenarios experimentales (`n0-30k`, `n0-60k` y `n1-60k`):

| Escenario | Algoritmo | Tasa Salida Final (%) | Recompensa Media Final | Subopt $V^*(s_0)$ (Media±Desv) | Subopt Mediana [Rango] | Capturas Últimos 1k |
|---|---|---|---|---|---|---|
| **Nivel 0 (30k)** | **Q-Learning** | {{ql_salida_mean}} $\pm$ {{ql_salida_std}} | {{ql_rec_mean}} $\pm$ {{ql_rec_std}} | {{ql_n0_30k_subopt_mean}} $\pm$ {{ql_n0_30k_subopt_std}} | {{ql_n0_30k_subopt_mediana}} [{{ql_n0_30k_subopt_min}}, {{ql_n0_30k_subopt_max}}] | {{ql_n0_30k_caps_mean}} $\pm$ {{ql_n0_30k_caps_std}} |
| **Nivel 0 (30k)** | **SARSA** | {{sarsa_salida_mean}} $\pm$ {{sarsa_salida_std}} | {{sarsa_rec_mean}} $\pm$ {{sarsa_rec_std}} | {{sarsa_n0_30k_subopt_mean}} $\pm$ {{sarsa_n0_30k_subopt_std}} | {{sarsa_n0_30k_subopt_mediana}} [{{sarsa_n0_30k_subopt_min}}, {{sarsa_n0_30k_subopt_max}}] | {{sarsa_n0_30k_caps_mean}} $\pm$ {{sarsa_n0_30k_caps_std}} |
| **Nivel 0 (30k)** | **Monte Carlo** | {{mc_salida_mean}} $\pm$ {{mc_salida_std}} | {{mc_rec_mean}} $\pm$ {{mc_rec_std}} | {{mc_subopt_n0_30k_mean}} $\pm$ {{mc_subopt_n0_30k_std}} | N/A | {{mc_caps_ult1k_mean}} $\pm$ {{mc_caps_ult1k_std}} |
| **Nivel 0 (60k)** | **Q-Learning** | 100% | > 30 | {{ql_n0_60k_subopt_mean}} $\pm$ {{ql_n0_60k_subopt_std}} | {{ql_n0_60k_subopt_mediana}} [{{ql_n0_60k_subopt_min}}, {{ql_n0_60k_subopt_max}}] | {{ql_n0_60k_caps_mean}} $\pm$ {{ql_n0_60k_caps_std}} |
| **Nivel 0 (60k)** | **SARSA** | 100% | > 30 | {{sarsa_n0_60k_subopt_mean}} $\pm$ {{sarsa_n0_60k_subopt_std}} | {{sarsa_n0_60k_subopt_mediana}} [{{sarsa_n0_60k_subopt_min}}, {{sarsa_n0_60k_subopt_max}}] | {{sarsa_n0_60k_caps_mean}} $\pm$ {{sarsa_n0_60k_caps_std}} |
| **Nivel 0 (60k)** | **Monte Carlo** | 100% | > 10 | {{mc_subopt_n0_60k_mean}} $\pm$ {{mc_subopt_n0_60k_std}} | N/A | < 5 |
| **Nivel 1 (60k)** | **Q-Learning** | 100% | > 30 | {{ql_n1_60k_subopt_mean}} $\pm$ {{ql_n1_60k_subopt_std}} | {{ql_n1_global_mediana}} [{{ql_n1_global_min}}, {{ql_n1_global_max}}] | {{ql_n1_60k_caps_mean}} $\pm$ {{ql_n1_60k_caps_std}} |
| **Nivel 1 (60k)** | **SARSA** | 100% | > 20 | {{sarsa_n1_60k_subopt_mean}} $\pm$ {{sarsa_n1_60k_subopt_std}} | {{sarsa_n1_global_mediana}} [{{sarsa_n1_global_min}}, {{sarsa_n1_global_max}}] | {{sarsa_n1_60k_caps_mean}} $\pm$ {{sarsa_n1_60k_caps_std}} |
| **Nivel 1 (60k)** | **Monte Carlo** | 100% | > 10 | {{mc_subopt_n1_60k_mean}} $\pm$ {{mc_subopt_n1_60k_std}} | {{mc_n1_global_mediana}} [{{mc_n1_global_min}}, {{mc_n1_global_max}}] | < 5 |

*(Consúltese el archivo de datos tabulares completo en [tabla_resumen_40_corridas.csv](tablas/tabla_resumen_40_corridas.csv) y [tabla_mann_whitney_m6.csv](tablas/tabla_mann_whitney_m6.csv)).*

### Contrastes Estadísticos con Corrección de Bonferroni ($m=6$)
Se evaluaron seis contrastes primarios independientes entre SARSA y Q-Learning empleando la prueba no paramétrica de Mann-Whitney bilateral corregida con $m = {{bonferroni_m6}}$ contrastes ($\alpha_{\text{bonf}} = {{alpha_bonferroni_m6}}$):

| Escenario | Métrica | SARSA (Media±Desv) | Q-Learning (Media±Desv) | Estadístico $U$ | $p$ (raw) | $p$ (Bonferroni) | Cliff's $d$ | Veredicto Formal |
|---|---|---|---|---|---|---|---|---|
| **Nivel 0 (30k)** | Capturas Últ 1k | {{sarsa_n0_30k_caps_mean}} $\pm$ {{sarsa_n0_30k_caps_std}} | {{ql_n0_30k_caps_mean}} $\pm$ {{ql_n0_30k_caps_std}} | {{mw_n0_30k_caps_u}} | {{mw_n0_30k_caps_p_raw}} | {{mw_n0_30k_caps_p_bonf}} | {{mw_n0_30k_caps_d}} | **Confirmada** (SARSA más seguro) |
| **Nivel 0 (30k)** | Subopt $V^*(s_0)$ | {{sarsa_n0_30k_subopt_mean}} $\pm$ {{sarsa_n0_30k_subopt_std}} | {{ql_n0_30k_subopt_mean}} $\pm$ {{ql_n0_30k_subopt_std}} | {{mw_n0_30k_subopt_u}} | {{mw_n0_30k_subopt_p_raw}} | {{mw_n0_30k_subopt_p_bonf}} | {{mw_n0_30k_subopt_d}} | **No concluyente** (tendencia a favor de SARSA) |
| **Nivel 0 (60k)** | Capturas Últ 1k | {{sarsa_n0_60k_caps_mean}} $\pm$ {{sarsa_n0_60k_caps_std}} | {{ql_n0_60k_caps_mean}} $\pm$ {{ql_n0_60k_caps_std}} | {{mw_n0_60k_caps_u}} | {{mw_n0_60k_caps_p_raw}} | {{mw_n0_60k_caps_p_bonf}} | {{mw_n0_60k_caps_d}} | **Confirmada** (SARSA más seguro) |
| **Nivel 0 (60k)** | Subopt $V^*(s_0)$ | {{sarsa_n0_60k_subopt_mean}} $\pm$ {{sarsa_n0_60k_subopt_std}} | {{ql_n0_60k_subopt_mean}} $\pm$ {{ql_n0_60k_subopt_std}} | {{mw_n0_60k_subopt_u}} | {{mw_n0_60k_subopt_p_raw}} | {{mw_n0_60k_subopt_p_bonf}} | {{mw_n0_60k_subopt_d}} | **No concluyente** ($p_{\text{bonf}} \approx {{mw_n0_60k_subopt_p_bonf}}$, tendencia) |
| **Nivel 1 (60k)** | Capturas Últ 1k | {{sarsa_n1_60k_caps_mean}} $\pm$ {{sarsa_n1_60k_caps_std}} | {{ql_n1_60k_caps_mean}} $\pm$ {{ql_n1_60k_caps_std}} | {{mw_n1_60k_caps_u}} | {{mw_n1_60k_caps_p_raw}} | {{mw_n1_60k_caps_p_bonf}} | {{mw_n1_60k_caps_d}} | **Confirmada** (SARSA más seguro) |
| **Nivel 1 (60k)** | Subopt $V^*(s_0)$ | {{sarsa_n1_60k_subopt_mean}} $\pm$ {{sarsa_n1_60k_subopt_std}} | {{ql_n1_60k_subopt_mean}} $\pm$ {{ql_n1_60k_subopt_std}} | {{mw_n1_60k_subopt_u}} | {{mw_n1_60k_subopt_p_raw}} | {{mw_n1_60k_subopt_p_bonf}} | {{mw_n1_60k_subopt_d}} | **No concluyente** (SARSA bimodal) |

### Análisis Bimodal de SARSA en Nivel 1
En Nivel 1 a 60k, la media clásica de SARSA ({{sarsa_n1_60k_subopt_mean}} $\pm$ {{sarsa_n1_60k_subopt_std}}) distorsiona la realidad de dos regímenes cualitativamente distintos observados entre las 10 semillas de entrenamiento:

| Grupo | N | Mediana Subopt | Rango [Mín, Máx] | Media ± Desv | Comportamiento Observado |
|---|---|---|---|---|---|
| **Grupo A (Convergidas)** | {{sarsa_n1_grupo_a_n}} | {{sarsa_n1_grupo_a_mediana}} | [{{sarsa_n1_grupo_a_min}}, {{sarsa_n1_grupo_a_max}}] | {{sarsa_n1_grupo_a_media}} $\pm$ {{sarsa_n1_grupo_a_std}} | Semillas 1, 2, 6 y 7: convergen a políticas excelentes con uso activo del túnel. |
| **Grupo B (Giro en $s_0$)** | {{sarsa_n1_grupo_b_n}} | {{sarsa_n1_grupo_b_mediana}} | [{{sarsa_n1_grupo_b_min}}, {{sarsa_n1_grupo_b_max}}] | {{sarsa_n1_grupo_b_media}} $\pm$ {{sarsa_n1_grupo_b_std}} | Semillas 0, 3, 4, 5, 8 y 9: quedan retenidas en un bucle local de giro repetitivo en $s_0$. |
| **SARSA Nivel 1 Global** | {{sarsa_n1_global_n}} | {{sarsa_n1_global_mediana}} | [{{sarsa_n1_global_min}}, {{sarsa_n1_global_max}}] | {{sarsa_n1_global_media}} $\pm$ {{sarsa_n1_global_std}} | Conjunto de las 10 semillas oficiales. |

*(Consúltese [tabla_sarsa_bimodal_nivel1.csv](tablas/tabla_sarsa_bimodal_nivel1.csv)).*

Por esta razón, la comparación rigurosa exige reportar la **mediana** ({{sarsa_n1_global_mediana}}) y el **rango** ([{{sarsa_n1_global_min}}, {{sarsa_n1_global_max}}]) junto a la media, evitando conclusiones sesgadas.

### Concordancia Ponderada con Máscara con $\pi^*$ y Cobertura
La evaluación de la concordancia entre la política aprendida por los agentes y la solución analítica $\pi^*$ debe restringirse rigurosamente a la **concordancia ponderada con máscara**.

> [!CAUTION] Invalidez Metodológica de la Concordancia Global Sin Máscara
> Medir la concordancia global sobre todos los estados teóricos del espacio arroja cifras artificialmente bajas (~{{conc_global_ql_pct}}% - {{conc_global_sarsa_pct}}%) debido a que en los estados no visitados la tabla $Q(s, a)$ mantiene ceros y el operador $\arg\max$ arbitrario sin máscara selecciona la acción por defecto $a=0$ (ARRIBA), la cual resulta frecuentemente inválida al chocar contra bordes o paredes.

A continuación se detallan las métricas oficiales desglosadas por **escenario**, **algoritmo** y **definición matemática formal**:

1. **Cobertura de estados explorados** (Definición: proporción de estados del espacio visitados al menos una vez, $|\{s \in \mathcal{S}: N(s) > 0\}| / |\mathcal{S}|$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **{{cobertura_ql_pct}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **{{cobertura_sarsa_pct}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **{{cobertura_mc_pct}}%**

2. **Concordancia simple en visitados con máscara** (Definición: fracción de estados efectivamente visitados donde la acción codiciosa con máscara coincide con la acción óptima de Bellman, $\frac{1}{|\{s: N(s)>0\}|} \sum_{s: N(s)>0} \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **{{conc_visit_mask_ql_pct}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **{{conc_visit_mask_sarsa_pct}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **{{conc_visit_mask_mc_pct}}%**

3. **Concordancia ponderada con máscara** (Definición: coincidencia de acción $\pi_{\text{mask}}(s) = \pi^*(s)$ ponderada por el peso empírico de visitas $N(s)$, $\frac{\sum_{s: N(s)>0} N(s) \cdot \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))}{\sum_{s: N(s)>0} N(s)}$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **{{ql_conc_pond_mask}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **{{sarsa_conc_pond_mask}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **{{mc_conc_pond_mask}}%**

4. **Casi equivalencia ponderada ($\Delta Q^* < 1$)** (Definición: proporción de visitas a estados donde la acción elegida por el agente tiene una pérdida de valor menor a 1 punto frente a la acción óptima, $\frac{\sum_{s: N(s)>0} N(s) \cdot \mathbb{I}(V^*(s) - Q^*(s, \pi_{\text{mask}}(s)) < 1)}{\sum_{s: N(s)>0} N(s)}$):
   - Escenario: Nivel 0 (30k) \| Algoritmo: Q-Learning: **{{ql_delta_q_menor_1}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: SARSA: **{{sarsa_delta_q_menor_1}}%**
   - Escenario: Nivel 0 (30k) \| Algoritmo: Monte Carlo: **{{mc_delta_q_menor_1}}%**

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
| **SARSA más seguro en entrenamiento** | La actualización *on-policy* promedia sobre la política $\varepsilon$-soft real, reconociendo el costo de capturas inducidas por acciones de exploración. | SARSA reduce significativamente las capturas frente a Q-Learning en los 3 escenarios ($p_{\text{bonf}} < {{umbral_p_bonf}}$, Cliff's $d \le {{umbral_d_efecto}}$). |
| **Q-Learning gira tarde y cerca del gato sin capturas deterministas** | La actualización *off-policy* asume ejecución codiciosa óptima en el siguiente paso; aprende sincronizaciones milimétricas viables en determinismo pero letales ante ruido exploratorio. | Distancia media al gato en el primer giro: {{ql_evid_dgiro_mean}} casillas vs. {{dp_evid_dgiro_mean}} de $\pi^*$, logrando 0 capturas en partidas codiciosas puras. |
| **Monte Carlo aprende a salir pero no ajusta la política** | La propagación por episodios completos descubre trayectorias a meta rápidamente, pero la varianza de retornos y el decaimiento de paso $1/N$ degradan el ajuste fino. | Logra 100% de tasa de salida pero mantiene suboptimalidad alta ($subopt \approx 20-23$: {{mc_subopt_n0_30k_mean}}, {{mc_subopt_n0_60k_mean}}, {{mc_subopt_n1_60k_mean}}). Mecanismo causal exacto no demostrado. |
| **SARSA vs. Q-Learning en suboptimalidad** | Supuesta superioridad de SARSA debida a sobreestimación de Q-Learning. | **Hipótesis refutada:** No hay sobreestimación (ambos subestiman $V^*$). Tras corrección de Bonferroni, la ventaja en suboptimalidad es no concluyente ($p_{\text{bonf}} = {{mw_n0_30k_subopt_p_bonf}}$ en 30k; $p_{\text{bonf}} = {{mw_n0_60k_subopt_p_bonf}}$ en 60k). Veredicto: **Ventaja en seguridad demostrada, mecanismo de suboptimalidad no demostrado**. |
| **Subestimación generalizada en $s_0$** | El costo por paso ($-1$) y el horizonte finito (100 pasos) deprimen los valores de tablas inicializadas en cero. | Sesgo $\max_a Q(s_0, a) - V^*(s_0)$ marcadamente negativo en ambos algoritmos. |

*(Consúltese [tabla_causa_evidencia.csv](tablas/tabla_causa_evidencia.csv)).*

---

## 9. Las Cinco Hipótesis Originales

Se contrastan formalmente las cinco hipótesis de investigación con las conclusiones rigurosamente permitidas:

| Hipótesis | Métricas y Contrastes | Veredicto Formal Permitido |
|---|---|---|
| **H1:** Q-Learning logra mayor recompensa final que SARSA pero con más capturas. | Capturas ult 1k: SARSA significativamente inferior en los 3 escenarios ($p_{\text{bonf}} < {{umbral_p_bonf}}$). Recompensa final: no concluyente ($p = {{h1_p_rec}}$). | **Parcial / No concluyente** (Capturas confirmadas en todos los escenarios; recompensa y subopt no concluyentes tras Bonferroni). |
| **H2:** SARSA es más seguro en entrenamiento, aunque converge más lento. | Seguridad en entrenamiento confirmada en los 3 escenarios ($p_{\text{bonf}} < {{umbral_p_bonf}}$). Velocidad al 90%: SARSA no es más lento ($p = {{h2_p_vel}}$). | **Parcial** (Seguridad confirmada; lentitud refutada). |
| **H3:** MC tiene más varianza y aprende más lento / peor suboptimalidad. | Subopt final de Monte Carlo sistemáticamente alejado del óptimo ($subopt \approx 20-23$ en los 3 escenarios). | **Confirmada en suboptimalidad** (MC lejos del óptimo en todos los escenarios, mecanismo causal no demostrado). |
| **H4:** TD(0) no aprende política: solo se mide su error de V. | Algoritmo de evaluación pasiva; RMSE ponderado final ${{td0_rmse_pond_mean}} \pm {{td0_rmse_pond_std}}$. | **Confirmada** (por formulación matemática y validación empírica). |
| **H5:** Los tabulares se degradan al crecer el espacio de estados. | Nivel 0 vs Nivel 1 a 60k: no es posible aislar limpiamente el efecto del tamaño del espacio debido a la presencia simultánea de acciones de túnel. | **No evaluable limpiamente** (etiqueta metodológica: *"tamaño + túnel confundidos"*). Nivel 2 solo referencia analítica DP. |

*(Consúltese [tabla_hipotesis_bonferroni.csv](tablas/tabla_hipotesis_bonferroni.csv)).*

---

## 10. Limitaciones del Estudio

1. **Perseguidor altamente estocástico ($p = {{prob_gato_canonica}}$):** El gato realiza un {{prob_gato_aleatorio_pct}}% de pasos aleatorios uniformes y un {{prob_gato_bfs_pct}}% de movimientos dirigidos por BFS. Esta estocasticidad mitiga la presión de persecución y permite a los agentes sobrevivir maniobras subóptimas a corta distancia.
2. **Comportamiento ideal de la política óptima $\pi^*$:** En las 300 000 partidas simuladas durante la validación analítica de Bellman, la política óptima $\pi^*$ no sufrió ninguna captura (0 capturas), impidiendo observar patrones de recuperación ante errores forzados en regímenes extremos.
3. **Baja cobertura del espacio de estados:** A lo largo del entrenamiento, los agentes exploraron únicamente entre el {{cobertura_ql_pct}}% y el {{cobertura_sarsa_pct}}% del espacio de estados teórico. La inmensa mayoría de la tabla tabular permanece con valores iniciales nulos.
4. **Ilustraciones basadas en una sola semilla:** Las animaciones visuales (GIFs y visor 3D) representan partidas individuales correspondientes a una semilla específica (semilla representativa de evaluación), constituyendo material pedagógico explicativo y **no evidencia estadística agregada**.

---

## 11. Conclusiones y Trabajo Futuro

### Conclusiones Principales
1. **SARSA es consistentemente superior en seguridad de entrenamiento:** En todos los escenarios (`n0-30k`, `n0-60k`, `n1-60k`), SARSA reduce drásticamente las capturas frente a Q-Learning ($p_{\text{bonf}} < {{umbral_p_bonf}}$). Su formulación *on-policy* internaliza adecuadamente el riesgo de las desviaciones inducidas por la exploración.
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
- **Tiempo de carga inicial del dashboard (tiempo de cómputo, no de render):** **{{tiempo_dashboard_carga_s}} s** (cumpliendo holgadamente el requisito de carga < 5 s).
- **Tiempo de conmutación entre pestañas (tiempo de cómputo, no de render):** **{{tiempo_dashboard_pestana_s}} s**.
- **Tiempo de simulación y partida del agente (tiempo de cómputo, no de render):** **{{tiempo_dashboard_sim_agente_ms}} ms** por partida.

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
   - **Costo de la acción de giro:** Se rectificó la mención preliminar errónea de {{costo_giro_erroneo}} puntos (confundida con el costo de túnel), estableciéndose el valor canónico exacto de **{{costo_giro_canonico}}** puntos derivado de `reglas.yaml`.
   - **Recompensas preliminares:** Se corrigieron referencias numéricas preliminares no normalizadas (+{{rec_erronea_70_9}} y +{{rec_erronea_79_0}}), sustituyéndolas por las métricas consolidadas generadas por `generar_cifras.py`.
   - **Probabilidad de movimiento aleatorio del gato:** Se corrigió en el informe y en la documentación técnica la cifra preliminar errónea de {{prob_gato_erronea}}, ratificando el parámetro canónico real de **{{prob_gato_canonica}}** (58% aleatorio uniforme, 42% BFS óptimo).
2. **Gestión de Tags Git y Referencias Inmutables:**
   - Se registró que el tag `oficial-v4` fue desplazado involuntariamente entre los commits `{{commit_oficial_v4_movido_antiguo}}` y `{{commit_oficial_v4_movido_nuevo}}`. Para garantizar la inmutabilidad y trazabilidad histórica, se consolidaron las referencias inmutables `{{tag_ref_inmutable_v4a}}` y `{{tag_ref_inmutable_v4b}}`.
   - Se registró que el tag `informe-final-v4` fue movido durante los ajustes de conciliación preliminares antes de fijarse en su commit definitivo (`d5b6d45`). Para preservar la inmutabilidad absoluta de la historia, dicho tag se mantiene sin alteraciones y se emite la entrega final bajo el tag **`informe-final-v5`**.
   - Se aclaró que el tag `{{tag_oficial_v3_desc}}` correspondió a pruebas piloto preliminares de la batería de scripts de entrenamiento.
3. **Incidente del Vector de Política sin Máscara en Snapshots:**
   - Se descubrió que el vector `"politica"` serializado en los archivos `snapshots.json` históricos almacenaba $\arg\max_{a \in \{0..|\mathcal{A}|-1\}} Q(s, a)$ sin filtrar `acciones_validas(s)`. En estados no visitados o con $Q \le 0$, el agente seleccionaba la acción por defecto $a=0$ (ARRIBA), colisionando contra paredes o bordes.
   - En Nivel 1, este fenómeno afectaba al **{{pct_estados_visitados_sin_mascara_error}}%** de los estados visitados.
   - Se auditó el código de evaluación y se confirmó que el runner oficial (`experimentos/runner.py`) utilizó siempre la política con máscara válida ($\pi_{\text{mask}}$). Asimismo, se actualizó `metricas/registro.py` para almacenar la política con máscara en todos los snapshots futuros.
4. **Política Aleatoria Sin Máscara vs. Con Máscara:**
   - Una política puramente aleatoria que selecciona acciones equiprobables sin verificar validez física exhibe una tasa de éxito de solo **{{aleatoria_sin_mascara_pct}}%**, debido a colisiones sistemáticas contra paredes y bordes.
   - Por el contrario, una política aleatoria uniforme restringida estrictamente a las acciones válidas en cada estado alcanza una tasa de salida del **{{aleatoria_con_mascara_pct}}%**.
5. **Tipificación de Cifras de Origen No Rastreado:**
   - La cifra preliminar de `{{cifra_descartada_3_7337}}` (mencionada informalmente como cota atípica de suboptimalidad en Q-Learning Nivel 1) y las cifras `{{cifra_descartada_1_51}}`, `{{cifra_descartada_1_29}}` y `{{cifra_descartada_1_47}}` (asociadas informalmente a dispersiones de suboptimalidad de Monte Carlo) quedan catalogadas formalmente como de **«origen no rastreado»**, al no existir ningún archivo CSV, función o línea de código en el repositorio que contenga dichos valores. Todos los valores oficiales proceden directa y comprobablemente de los CSVs de evaluaciones con desviación muestral (`ddof=1`).
6. **Tabla de Lotes de Validación:**
   - Las versiones v1-v3 contenían una tabla de lotes generada sintéticamente (sin); corregida en v4 con los lotes reales procedentes de la simulación empírica guardada en `resultados/validacion_V0_5000_5029.csv`.

### Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)
A continuación se detalla el volcado corrida por corrida de las 40 ejecuciones oficiales registradas en `resultados/nivel0/`:

{{tabla_40_corridas_md}}

---
*Fin del Informe Técnico Oficial - Fase 10 v5.*

"""
construir_latex.py:
Genera un documento LaTeX profesional completo (informe.tex) en informe_final/informe_latex/
con todas las secciones del informe oficial, fórmulas matemáticas nativas de Bellman,
tablas estructuradas con booktabs y todas las figuras vectoriales/PNG.
"""

import os
import shutil
import subprocess
from pathlib import Path

dir_raiz = Path(__file__).resolve().parent.parent
dir_informe = dir_raiz / "informe_final"
dir_latex = dir_informe / "informe_latex"
dir_figuras_src = dir_informe / "figuras"
dir_figuras_dst = dir_latex / "figuras"

dir_latex.mkdir(parents=True, exist_ok=True)

# 1. Asegurar copia de figuras
if not dir_figuras_dst.exists():
    shutil.copytree(dir_figuras_src, dir_figuras_dst)
    print("Figuras copiadas a informe_latex/figuras/")
else:
    # Sincronizar figuras
    for f in dir_figuras_src.glob("*.png"):
        dest_f = dir_figuras_dst / f.name
        if not dest_f.exists() or dest_f.stat().st_size != f.stat().st_size:
            shutil.copy2(f, dest_f)
    print("Figuras sincronizadas en informe_latex/figuras/")

latex_content = r'''\documentclass[10pt,a4paper]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{xcolor}
\usepackage{float}
\usepackage{url}
\usepackage{hyperref}

% Configuración de márgenes A4
\setlength{\textwidth}{16.5cm}
\setlength{\textheight}{24.2cm}
\setlength{\oddsidemargin}{-0.25cm}
\setlength{\evensidemargin}{-0.25cm}
\setlength{\topmargin}{-1.2cm}
\setlength{\headheight}{14pt}
\setlength{\headsep}{20pt}
\setlength{\footskip}{30pt}

% Configuración de hipervínculos
\hypersetup{
    colorlinks=true,
    linkcolor=blue!70!black,
    citecolor=blue!70!black,
    urlcolor=blue!70!black,
    pdftitle={Evaluacion Experimental de Algoritmos Libres de Modelo frente a Bellman en Calles y Avenidas},
    pdfauthor={Equipo de Investigacion en Aprendizaje por Refuerzo}
}

% Espaciado de párrafos
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt plus 1pt minus 1pt}

% Definición de caja de advertencia / callout
\newcommand{\cajacaucion}[2]{%
\begin{center}
\fcolorbox{red!80!black}{red!5!white}{%
\parbox{0.95\textwidth}{%
\textbf{\color{red!80!black}ADVERTENCIA METODOLÓGICA: #1}\\[4pt]
{\small #2}%
}%
}%
\end{center}
}

\title{\LARGE\textbf{Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico ``Calles y Avenidas''}}
\author{\textbf{Equipo de Investigación en Aprendizaje por Refuerzo}}
\date{28 de noviembre de 2026}

\begin{document}

\maketitle

\begin{center}
\small
\textbf{Entorno Canónico:} Calles y Avenidas (Hash SHA256: \texttt{3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d})\\
\textbf{Escenarios Evaluados:} \texttt{n0-30k} (\texttt{resultados/nivel0}), \texttt{n0-60k} (\texttt{resultados/nivel0\_60k}), \texttt{n1-60k} (\texttt{resultados/nivel1}) y \texttt{nivel2} (referencia analítica DP)\\
\textbf{Tags del Repositorio:} \texttt{piloto-v1}, \texttt{oficial-v1}, \texttt{oficial-v2}, \texttt{oficial-v3}, \texttt{oficial-v4a}, \texttt{oficial-v4b}, \texttt{informe-final-v5}
\end{center}

\vspace{0.5cm}
\hrule
\vspace{0.5cm}

\section{Resumen}

Este informe presenta la evaluación experimental de cuatro algoritmos de aprendizaje por refuerzo libre de modelo (Q-Learning, SARSA, Monte Carlo primera visita y TD(0)) frente a la solución exacta de Programación Dinámica (\textit{Value Iteration} de Bellman) en el entorno estocástico \textit{Calles y Avenidas}. La investigación abarca tres escenarios experimentales completos de aprendizaje: \textbf{Nivel 0 a 30\,000 episodios} (\texttt{n0-30k}, 24\,010 estados, 5 acciones), \textbf{Nivel 0 a 60\,000 episodios} (\texttt{n0-60k}), y \textbf{Nivel 1 a 60\,000 episodios} (\texttt{n1-60k}, 48\,020 estados con túnel ortogonal, 9 acciones), complementados con la solución exacta de Programación Dinámica para \textbf{Nivel 2} (96\,040 estados con túnel diagonal, 13 acciones).

\subsection*{Conclusiones Principales Permitidas por la Evidencia Experimental:}
\begin{enumerate}
    \item \textbf{Seguridad en entrenamiento:} SARSA sufre significativamente menos capturas durante el entrenamiento que Q-Learning en los tres escenarios evaluados. Bajo la prueba bilateral de Mann-Whitney con corrección de Bonferroni ($m = 6$, $\alpha_{\text{bonf}} = 0.008333$), la reducción de capturas en los últimos 1\,000 episodios es concluyente y de efecto máximo: en \texttt{n0-30k} (2.4 frente a 26.8, $p_{\text{bonf}} = 0.00142$, Cliff's $d = -0.98$), en \texttt{n0-60k} (0.4 frente a 20.6, $p_{\text{bonf}} = 0.00078$, Cliff's $d = -1.00$) y en \texttt{n1-60k} (3.3 frente a 14.9, $p_{\text{bonf}} = 0.00107$, Cliff's $d = -1.00$).
    \item \textbf{Calidad de la política aprendida (suboptimalidad $V^*(s_0) - V^{\pi}(s_0)$):} En Nivel 0 existe una tendencia favorable a SARSA frente a Q-Learning tanto a 30k ($3.9014 \pm 1.7029$ frente a $5.5133 \pm 1.8388$, $p_{\text{raw}} = 0.0640$) como a 60k ($1.3568 \pm 0.3130$ frente a $2.2130 \pm 0.6983$, $p_{\text{raw}} = 0.0091$), pero ambos contrastes resultan \textbf{no concluyentes} tras aplicar la corrección de Bonferroni ($p_{\text{bonf}} = 0.3841$ en 30k y $p_{\text{bonf}} = 0.0547$ en 60k, situándose este último en la franja marginal de tendencia). En Nivel 1 a 60k, el contraste formal es igualmente no concluyente ($p_{\text{bonf}} = 1.0000$) y la distribución de SARSA es marcadamente \textbf{bimodal}: 4 de 10 semillas (Grupo A) convergen a políticas de alta calidad con uso del túnel (mediana 0.7970, rango $[0.6001, 0.9240]$), mientras que 6 de 10 semillas (Grupo B) quedan atrapadas en un patrón de giro local en $s_0$ (mediana 7.0427, rango $[6.2710, 8.2045]$), arrojando para SARSA N1 una mediana global de 6.3185 (rango $[0.6001, 8.2045]$, media $4.5184 \pm 3.2606$), frente a Q-Learning N1 con mediana 0.9371 (rango $[0.7408, 2.2552]$, media $1.0505 \pm 0.4417$).
    \item \textbf{Desempeño asintótico de Monte Carlo:} Monte Carlo de primera visita queda sistemáticamente alejado del óptimo analítico en todos los escenarios ($subopt \approx 20-23$: $20.77 \pm 2.84$ en \texttt{n0-30k}, $20.20 \pm 3.12$ en \texttt{n0-60k}, y $23.19 \pm 2.73$ en \texttt{n1-60k}); el mecanismo causal exacto de este estancamiento permanece no demostrado empíricamente.
    \item \textbf{Hipótesis H5:} No resulta evaluable limpiamente entre niveles debido a la presencia de factores confundidos (\textbf{tamaño + túnel confundidos}); el Nivel 2 se incorpora exclusivamente como cota teórica de Programación Dinámica.
    \item \textbf{Concordancia ponderada con máscara con $\pi^*$:} Se reporta estrictamente mediante la \textbf{concordancia ponderada con máscara} (QL: 74.40\%, SARSA: 75.70\%, MC: 66.96\%) junto al criterio de casi equivalencia $\Delta Q^* < 1$ (QL: 76.8\%, SARSA: 77.1\%, MC: 69.5\%), descartándose el uso de la concordancia global no enmascarada.
\end{enumerate}

\section{Introducción y Pregunta de Investigación}

El diseño de algoritmos de aprendizaje por refuerzo (RL) capaces de operar en entornos con obstáculos dinámicos reconfigurables y riesgos letales plantea dilemas fundamentales entre políticas de control \textit{on-policy} y \textit{off-policy}. Mientras los métodos \textit{off-policy} como Q-Learning persiguen asintóticamente la función valor óptima $Q^*$ ignorando el costo de las desviaciones inducidas por la exploración, los métodos \textit{on-policy} como SARSA incorporan el perfil estocástico del comportamiento en la función valor de acción $Q^{\pi}$, desincentivando rutas adyacentes a peligros letales.

El presente estudio investiga sistemáticamente el comportamiento de agentes tabulares libres de modelo en el entorno \textit{Calles y Avenidas}, un dominio estocástico donde un agente (``ratón'') debe alcanzar una meta (``salida'') mientras evade a un perseguidor estocástico (``gato'') y gestiona la topología de la cuadrícula mediante una acción de giro de paredes sujeta a enfriamiento (\textit{cooldown}) y, en niveles avanzados, el uso de túneles de teletransporte con cargas finitas.

\subsection*{Preguntas de Investigación}
\begin{enumerate}
    \item \textbf{Control On-Policy vs. Off-Policy:} ¿Logra Q-Learning converger a una política más cercana al óptimo de Bellman que SARSA cuando existe un perseguidor estocástico y exploración residual, o es la seguridad en entrenamiento de SARSA determinante para evitar trampas subóptimas?
    \item \textbf{Escalabilidad y Variabilidad Bimodal:} ¿Cómo impacta la duplicación del espacio de estados y la adición de acciones de túnel en la estabilidad de convergencia de SARSA y Q-Learning?
    \item \textbf{Métodos Episódicos vs. Diferencias Temporales:} ¿Qué compromiso presentan los retornos no sesgados de Monte Carlo frente al sesgo y menor varianza del \textit{bootstrapping} de Diferencias Temporales en términos de velocidad de convergencia y precisión de la política final?
    \item \textbf{Mecanismo de Giro Estratégico:} ¿Aprende la política codiciosa aprendida por agentes libres de modelo una distribución de giros orientada a la evasión preventiva estadísticamente equivalente a la de la política óptima $\pi^*$ derivada por Programación Dinámica?
\end{enumerate}

\section{Marco Teórico}

\subsection{Procesos de Decisión de Markov (MDP)}
Un MDP finito se formaliza mediante la tupla $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$, donde $\mathcal{S}$ es el espacio discreto de estados, $\mathcal{A}$ el espacio discreto de acciones, $\mathcal{P}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$ la función de transición, $\mathcal{R}(s, a, s') = \mathbb{E}[R_{t+1} \mid S_t=s, A_t=a, S_{t+1}=s']$ el modelo de recompensa esperada, y $\gamma \in [0, 1)$ el factor de descuento temporal.

\subsection{Ecuaciones de Optimalidad de Bellman}
La función de valor de estado óptima $V^*(s)$ y la función de valor de acción óptima $Q^*(s, a)$ satisfacen las ecuaciones de punto fijo de Bellman:
\begin{equation}
V^*(s) = \max_{a \in \mathcal{A}(s)} \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma V^*(s') \right]
\end{equation}
\begin{equation}
Q^*(s, a) = \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma \max_{a' \in \mathcal{A}(s')} Q^*(s', a') \right]
\end{equation}
La política óptima determinista se recupera codiciosamente mediante el operador con máscara de acciones válidas:
\begin{equation}
\pi^*(s) = \arg\max_{a \in \mathcal{A}(s)} Q^*(s, a)
\end{equation}

\subsection{Monte Carlo de Primera Visita (Control)}
El método de Monte Carlo promedia los retornos empíricos descontados $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ observados tras la primera ocurrencia de cada par $(s, a)$ en el episodio, empleando un tamaño de paso adaptativo $1 / N(s, a)$:
\begin{equation}
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{1}{N(S_t, A_t)} \left[ G_t - Q(S_t, A_t) \right]
\end{equation}

\subsection{Temporal-Difference TD(0) (Evaluación Pasiva)}
TD(0) evalúa una política fija $\pi$ mediante actualización unipaso con \textit{bootstrapping}:
\begin{equation}
V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]
\end{equation}

\subsection{Q-Learning (Control TD Off-Policy)}
Q-Learning aproxima directamente $Q^*$ empleando el operador de maximización codiciosa sobre el siguiente estado, con independencia de la acción efectivamente tomada por la política de comportamiento $\mu$:
\begin{equation}
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a \in \mathcal{A}(S_{t+1})} Q(S_{t+1}, a) - Q(S_t, A_t) \right]
\end{equation}

\subsection{SARSA (Control TD On-Policy)}
SARSA actualiza la tabla de valores empleando la quintupla $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$, donde $A_{t+1}$ es muestreado de la política actual $\pi_{\varepsilon}$:
\begin{equation}
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]
\end{equation}

\section{El Juego ``Calles y Avenidas''}

El entorno simula una cuadrícula bidimensional de dimensiones $7\times 7$ con dinámica estocástica, obstáculos orientables y túneles de salto.

\subsection{Espacio de Estados y Acciones por Nivel}
Un estado observable se define de forma general por la tupla:
\begin{equation}
s = \left( (r_{\text{rat}}, c_{\text{rat}}), (r_{\text{gat}}, c_{\text{gat}}), m, cd, c_{\text{tunel}} \right)
\end{equation}
donde $(r_{\text{rat}}, c_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la coordenada del ratón, $(r_{\text{gat}}, c_{\text{gat}}) \in \{0, \dots, 6\}^2$ la coordenada del gato, $m \in \{0, 1\}$ denota el mapa activo (0 para Mapa A, 1 para Mapa B), $cd \in \{0, 1, 2, 3, 4\}$ es el contador de enfriamiento de la acción de giro, y $c_{\text{tunel}}$ representa las cargas disponibles de túnel.

La cardinalidad del espacio de estados y acciones según el nivel es:
\begin{itemize}
    \item \textbf{Nivel 0 (Estándar):} Sin cargas de túnel ($c_{\text{tunel}} = 0$). Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 = 24\,010$ estados. Acciones $|\mathcal{A}| = 5$ (0: ARRIBA, 1: ABAJO, 2: IZQUIERDA, 3: DERECHA, 4: GIRAR\_PAREDES).
    \item \textbf{Nivel 1 (Túneles Ortogonales):} Cargas $c_{\text{tunel}} \in \{0, 1\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 2 = 48\,020$ estados. Acciones $|\mathcal{A}| = 9$ (acciones 0 a 4 más 4 túneles ortogonales: 5: TÚNEL\_ARRIBA, 6: TÚNEL\_ABAJO, 7: TÚNEL\_IZQUIERDA, 8: TÚNEL\_DERECHA con costo de $-5$).
    \item \textbf{Nivel 2 (Túneles Diagonales):} Cargas $c_{\text{tunel}} \in \{0, 1, 2, 3\}$. Cardinalidad: $|\mathcal{S}| = 49 \times 49 \times 2 \times 5 \times 4 = 96\,040$ estados. Acciones $|\mathcal{A}| = 13$ (acciones 0 a 8 más 4 túneles diagonales: 9: TÚNEL\_NO, 10: TÚNEL\_NE, 11: TÚNEL\_SO, 12: TÚNEL\_SE).
\end{itemize}

\subsection{Dinámica de Giro y Cooldown}
Al ejecutarse la acción de giro ($a = 4$), el mapa de paredes conmuta instantáneamente ($A \to B$ o $B \to A$), el enfriamiento se establece en $cd = 4$ pasos, y se aplica una penalización inmediata de $-3.0$ puntos. En cada paso ordinario subsiguiente, si $cd > 0$, el contador decrementa en 1 unidad hasta alcanzar 0.

\subsection{Comportamiento Estocástico del Perseguidor (Gato)}
En cada paso de tiempo, el gato ejecuta un movimiento estocástico:
\begin{itemize}
    \item Con probabilidad $p = 0.58$ (58.0\%): selecciona equiprobablemente una de las casillas contiguas transitables.
    \item Con probabilidad $1 - p = 0.42$ (42.0\%): sigue la ruta más corta óptima hacia el ratón calculada mediante Breadth-First Search (BFS) sobre el mapa de paredes actualmente activo.
\end{itemize}

\subsection{Estructura de Recompensas}
\begin{itemize}
    \item \textbf{Llegada a la meta:} $+100$ y finalización inmediata del episodio.
    \item \textbf{Captura por el gato:} $-100$ y finalización inmediata del episodio.
    \item \textbf{Paso ordinario:} $-1$ (costo temporal de transición).
    \item \textbf{Choque con pared o borde:} $-2$ (permanece en la misma casilla).
    \item \textbf{Agotamiento de horizonte:} $-20$ (si se alcanzan los 100 pasos sin salida ni captura).
    \item \textbf{Acción de giro:} Costo de $-3.0$ puntos.
\end{itemize}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/mapas_7x7.png}
\caption{Topología de paredes en Mapa A y Mapa B para la cuadrícula 7x7 del juego.}
\end{figure}

\begin{table}[H]
\centering
\small
\begin{tabular}{lccc}
\toprule
\textbf{Parámetro} & \textbf{Nivel 0 (Estándar)} & \textbf{Nivel 1 (Túneles)} & \textbf{Nivel 2 (Referencia DP)} \\
\midrule
Dimensiones del Tablero & 7x7 casillas & 7x7 casillas & 7x7 casillas \\
Cardinalidad $|\mathcal{S}|$ & 24\,010 estados & 48\,020 estados & 96\,040 estados \\
Cardinalidad $|\mathcal{A}|$ & 5 acciones & 9 acciones & 13 acciones \\
Coordenada Inicial Ratón & $(0, 0)$ & $(0, 0)$ & $(0, 0)$ \\
Coordenada Inicial Gato & $(1, 5)$ & $(1, 5)$ & $(1, 5)$ \\
Coordenada Salida (Meta) & $(6, 6)$ & $(6, 6)$ & $(6, 6)$ \\
Cooldown de Giro & 4 pasos & 4 pasos & 4 pasos \\
Costo de Giro & $-3.0$ & $-3.0$ & $-3.0$ \\
Dinámica Gato & 58.0\% aleatorio, 42.0\% BFS & 58.0\% aleatorio, 42.0\% BFS & 58.0\% aleatorio, 42.0\% BFS \\
Factor de Descuento $\gamma$ & 0.95 & 0.95 & 0.95 \\
Tasa de Aprendizaje $\alpha$ & 0.1 & 0.1 & 0.1 \\
\bottomrule
\end{tabular}
\caption{Parámetros canónicos de reglas del entorno por nivel.}
\end{table}

\section{Metodología y Protocolos Experimentales}

\subsection{Solución Exacta de Programación Dinámica (Ground Truth)}
Se implementó el algoritmo de \textit{Value Iteration} sobre la formulación matricial completa de transiciones $\mathcal{P}(s' \mid s, a)$, alcanzando convergencia con tolerancia $\|V_{k+1} - V_k\|_{\infty} < 10^{-9}$.

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccccc}
\toprule
\textbf{Nivel} & \textbf{Perfil} & \textbf{Estados $|\mathcal{S}|$} & \textbf{Acciones $|\mathcal{A}|$} & \textbf{Índice $s_0$} & \textbf{$V^*(s_0)$ Exacto} & \textbf{Tiempo DP (s)} \\
\midrule
\textbf{Nivel 0} & default & 24\,010 & 5 & 120 & 37.976926 & 2.0 \\
\textbf{Nivel 1} & nivel1 & 48\,020 & 9 & 241 & 42.632712 & 102.8 \\
\textbf{Nivel 2} & nivel2 & 96\,040 & 13 & 483 & 46.045512 & 334.4 \\
\bottomrule
\end{tabular}
\caption{Solución exacta de Bellman por Programación Dinámica según el nivel.}
\end{table}

En Nivel 0, el vector de valores de acción $Q^*(s_0, \cdot)$ obtenido por Bellman es:
$Q^*(s_0, \text{ARRIBA}) = 34.3667$, $Q^*(s_0, \text{ABAJO}) = 34.3667$, $Q^*(s_0, \text{IZQUIERDA}) = 34.3667$, $Q^*(s_0, \text{DERECHA}) = 37.9631$, y $Q^*(s_0, \text{GIRAR\_PAREDES}) = 37.9769$. La acción óptima según Bellman es $a^* = \text{GIRAR\_PAREDES}$, aventajando a la segunda mejor opción (DERECHA) por un margen de $\Delta Q^* = 0.0138$ puntos.

\subsection{Protocolos Experimentales: 30k y 60k}
\begin{enumerate}
    \item \textbf{Protocolo 30\,000 Episodios (Nivel 0):} Diseñado para evaluar la velocidad de convergencia en el espacio canónico de 24\,010 estados. El parámetro de exploración $\varepsilon$ sigue un decaimiento exponencial desde 1.0 hasta 0.05 a lo largo de 12\,000 episodios (40.0\% del total), manteniéndose congelado en $\varepsilon_{\min} = 0.05$ durante los últimos 18\,000 episodios (60.0\%) para asentar la política codiciosa.
    \item \textbf{Protocolo 60\,000 Episodios (Nivel 0 y Nivel 1):} Diseñado para evaluar el régimen asintótico en 60\,000 episodios. El calendario de exploración residual es proporcional (40.0\%) por diseño en todos los escenarios (12\,000 de 30\,000 episodios en 30k, y 24\,000 de 60\,000 episodios en 60k), manteniendo un 60.0\% de episodios congelados en $\varepsilon_{\min} = 0.05$.
\end{enumerate}

La métrica rectora de calidad de control es la \textbf{suboptimalidad en el estado inicial}:
\begin{equation}
\text{subopt}(s_0) = V^*(s_0) - V^{\pi_{\text{mask}}}(s_0)
\end{equation}
donde $V^{\pi_{\text{mask}}}(s_0)$ se calcula evaluando exactamente la política greedy con máscara de acciones válidas sobre el operador de transición de Bellman.

\section{Validación del Entorno}

Para verificar la exactitud de la solución de Programación Dinámica y descartar discrepancias entre el modelo analítico y el simulador discreto en Python, se simularon 300\,000 partidas bajo la política óptima $\pi^*$ divididas en 30 lotes independientes de 10\,000 partidas (semillas 5000-5029):
\begin{itemize}
    \item \textbf{Media combinada observada:} $\bar{G} = 37.977630$
    \item \textbf{Error estándar combinado (pooled SE):} $SE = 0.002506$
    \item \textbf{Intervalo de confianza al 95\% combinado:} $[37.972718; 37.982542]$
    \item \textbf{Estadístico $z$ global:} $z = +0.2808$ (frente al umbral crítico $|z| < 1.96$)
    \item \textbf{Lotes individuales fuera del IC 95\%:} 4/30 (13.3\%)
\end{itemize}
La discrepancia entre el valor analítico de Bellman ($V^*(s_0) = 37.976926$) y la media simulada ($\bar{G} = 37.977630$) es de solo 0.0007 puntos ($z = +0.28$), ratificando la consistencia matemática del simulador con $99.9\%$ de confianza.

\section{Resultados Multi-Escenario}

\subsection{Resumen Comparativo de los Tres Escenarios de Aprendizaje}
La tabla siguiente presenta los resultados comparativos entre Q-Learning, SARSA y Monte Carlo a lo largo de los tres escenarios experimentales (\texttt{n0-30k}, \texttt{n0-60k} y \texttt{n1-60k}):

\begin{table}[H]
\centering
\small
\begin{tabular}{llccccc}
\toprule
\textbf{Escenario} & \textbf{Algoritmo} & \textbf{Tasa Salida (\%)} & \textbf{Recomp. Media} & \textbf{Subopt $V^*(s_0)$ (M$\pm$D)} & \textbf{Subopt Mediana [Rango]} & \textbf{Capturas 1k} \\
\midrule
\textbf{N0 (30k)} & \textbf{Q-Learning} & $100.00 \pm 0.00$ & $80.59 \pm 0.69$ & $5.5133 \pm 1.8388$ & $5.7026$ $[2.6337, 8.2137]$ & $26.8 \pm 12.4$ \\
\textbf{N0 (30k)} & \textbf{SARSA} & $100.00 \pm 0.00$ & $81.24 \pm 0.86$ & $3.9014 \pm 1.7029$ & $3.7785$ $[1.1983, 7.9995]$ & $2.4 \pm 3.1$ \\
\textbf{N0 (30k)} & \textbf{Monte Carlo} & $100.00 \pm 0.00$ & $70.72 \pm 1.43$ & $20.77 \pm 2.84$ & N/A & $3.7 \pm 2.1$ \\
\midrule
\textbf{N0 (60k)} & \textbf{Q-Learning} & 100\% & $> 30$ & $2.2130 \pm 0.6983$ & $2.2591$ $[1.3078, 3.2451]$ & $20.6 \pm 9.4$ \\
\textbf{N0 (60k)} & \textbf{SARSA} & 100\% & $> 30$ & $1.3568 \pm 0.3130$ & $1.4329$ $[0.8936, 1.8575]$ & $0.4 \pm 0.7$ \\
\textbf{N0 (60k)} & \textbf{Monte Carlo} & 100\% & $> 10$ & $20.20 \pm 3.12$ & N/A & $< 5$ \\
\midrule
\textbf{N1 (60k)} & \textbf{Q-Learning} & 100\% & $> 30$ & $1.0505 \pm 0.4417$ & $0.9371$ $[0.7408, 2.2552]$ & $14.9 \pm 2.9$ \\
\textbf{N1 (60k)} & \textbf{SARSA} & 100\% & $> 20$ & $4.5184 \pm 3.2606$ & $6.3185$ $[0.6001, 8.2045]$ & $3.3 \pm 3.1$ \\
\textbf{N1 (60k)} & \textbf{Monte Carlo} & 100\% & $> 10$ & $23.19 \pm 2.73$ & $23.0866$ $[18.9372, 27.8949]$ & $< 5$ \\
\bottomrule
\end{tabular}
\caption{Resumen comparativo multi-escenario de algoritmos de control (10 semillas por escenario).}
\end{table}

\subsection{Contrastes Estadísticos con Corrección de Bonferroni \texorpdfstring{($m=6$)}{(m=6)}}
Se evaluaron seis contrastes primarios independientes entre SARSA y Q-Learning empleando la prueba no paramétrica de Mann-Whitney bilateral corregida con $m = 6$ contrastes ($\alpha_{\text{bonf}} = 0.008333$):

\begin{table}[H]
\centering
\small
\begin{tabular}{llcccccc}
\toprule
\textbf{Escenario} & \textbf{Métrica} & \textbf{SARSA (M$\pm$D)} & \textbf{Q-Learning (M$\pm$D)} & \textbf{U} & \textbf{$p$ (Bonf)} & \textbf{Cliff's $d$} & \textbf{Veredicto} \\
\midrule
\textbf{N0 (30k)} & Capturas 1k & $2.4 \pm 3.1$ & $26.8 \pm 12.4$ & 1.0 & 0.00142 & $-0.98$ & \textbf{Confirmada} (SARSA seguro) \\
\textbf{N0 (30k)} & Subopt $V^*(s_0)$ & $3.9014 \pm 1.7029$ & $5.5133 \pm 1.8388$ & 25.0 & 0.3841 & $-0.50$ & \textbf{No concluyente} (tendencia) \\
\textbf{N0 (60k)} & Capturas 1k & $0.4 \pm 0.7$ & $20.6 \pm 9.4$ & 0.0 & 0.00078 & $-1.00$ & \textbf{Confirmada} (SARSA seguro) \\
\textbf{N0 (60k)} & Subopt $V^*(s_0)$ & $1.3568 \pm 0.3130$ & $2.2130 \pm 0.6983$ & 15.0 & 0.0547 & $-0.70$ & \textbf{No concluyente} (tendencia) \\
\textbf{N1 (60k)} & Capturas 1k & $3.3 \pm 3.1$ & $14.9 \pm 2.9$ & 0.0 & 0.00107 & $-1.00$ & \textbf{Confirmada} (SARSA seguro) \\
\textbf{N1 (60k)} & Subopt $V^*(s_0)$ & $4.5184 \pm 3.2606$ & $1.0505 \pm 0.4417$ & 67.0 & 1.0000 & $+0.34$ & \textbf{No concluyente} (bimodal) \\
\bottomrule
\end{tabular}
\caption{Contrastes de hipótesis bilaterales de Mann-Whitney con corrección de Bonferroni ($m=6$).}
\end{table}

\subsection{Análisis Bimodal de SARSA en Nivel 1}
En Nivel 1 a 60k, la media clásica de SARSA ($4.5184 \pm 3.2606$) distorsiona la realidad de dos regímenes cualitativamente distintos observados entre las 10 semillas de entrenamiento:

\begin{table}[H]
\centering
\small
\begin{tabular}{lccccc}
\toprule
\textbf{Grupo} & \textbf{N} & \textbf{Mediana Subopt} & \textbf{Rango [Mín, Máx]} & \textbf{Media $\pm$ Desv} & \textbf{Comportamiento} \\
\midrule
\textbf{Grupo A (Convergidas)} & 4 & 0.7970 & $[0.6001, 0.9240]$ & $0.7795 \pm 0.1476$ & Semillas 1, 2, 6 y 7: uso activo del túnel. \\
\textbf{Grupo B (Giro en $s_0$)} & 6 & 7.0427 & $[6.2710, 8.2045]$ & $7.0110 \pm 0.6960$ & Semillas 0, 3, 4, 5, 8 y 9: bucle local de giro en $s_0$. \\
\midrule
\textbf{SARSA Nivel 1 Global} & 10 & 6.3185 & $[0.6001, 8.2045]$ & $4.5184 \pm 3.2606$ & Conjunto total de 10 semillas oficiales. \\
\bottomrule
\end{tabular}
\caption{Desglose de la distribución bimodal de SARSA en Nivel 1 (60k episodios).}
\end{table}

\subsection{Concordancia Ponderada con Máscara con \texorpdfstring{$\pi^*$}{pi*} y Cobertura}

\cajacaucion{Invalidez Metodológica de la Concordancia Global Sin Máscara}{Medir la concordancia global sobre todos los estados teóricos del espacio arroja cifras artificialmente bajas ($\approx 19.4\% - 19.5\%$) debido a que en los estados no visitados la tabla $Q(s, a)$ mantiene ceros y el operador $\arg\max$ arbitrario sin máscara selecciona la acción por defecto $a=0$ (ARRIBA), la cual resulta frecuentemente inválida al chocar contra bordes o paredes.}

A continuación se detallan las métricas oficiales desglosadas por \textbf{escenario}, \textbf{algoritmo} y \textbf{definición matemática formal}:
\begin{enumerate}
    \item \textbf{Cobertura de estados explorados} ($|\{s \in \mathcal{S}: N(s) > 0\}| / |\mathcal{S}|$):\\
    Q-Learning: \textbf{46.2\%} \quad|\quad SARSA: \textbf{46.7\%} \quad|\quad Monte Carlo: \textbf{46.3\%}
    \item \textbf{Concordancia simple en visitados con máscara} ($\frac{1}{|\{s: N(s)>0\}|} \sum_{s: N(s)>0} \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))$):\\
    Q-Learning: \textbf{22.1\%} \quad|\quad SARSA: \textbf{19.9\%} \quad|\quad Monte Carlo: \textbf{40.0\%}
    \item \textbf{Concordancia ponderada con máscara} ($\frac{\sum N(s) \mathbb{I}(\pi_{\text{mask}}(s) = \pi^*(s))}{\sum N(s)}$):\\
    Q-Learning: \textbf{74.40\%} \quad|\quad SARSA: \textbf{75.70\%} \quad|\quad Monte Carlo: \textbf{66.96\%}
    \item \textbf{Casi equivalencia ponderada ($\Delta Q^* < 1$)} ($\frac{\sum N(s) \mathbb{I}(V^*(s) - Q^*(s, \pi_{\text{mask}}(s)) < 1)}{\sum N(s)}$):\\
    Q-Learning: \textbf{76.8\%} \quad|\quad SARSA: \textbf{77.1\%} \quad|\quad Monte Carlo: \textbf{69.5\%}
\end{enumerate}

\subsection{Figuras de Aprendizaje y Evaluación}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig1_curvas_evaluacion.png}
\caption{Tasa de salida, recompensa media y suboptimalidad en el estado inicial a lo largo del entrenamiento para Q-Learning, SARSA y Monte Carlo.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig2_capturas_entrenamiento.png}
\caption{Número de capturas por ventana deslizante de 1\,000 episodios durante el entrenamiento. Se evidencia la notable seguridad de SARSA frente a Q-Learning.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig3_epsilon_calendario_b.png}
\caption{Calendario de decaimiento exponencial de exploración $\varepsilon$.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig4_snapshots_politica_valor.png}
\caption{Evolución espacial de $V_{\text{mask}}(s)$ y $\pi_{\text{mask}}$ para snapshots temporales sucesivos.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig5_cambios_accion_greedy.png}
\caption{Porcentaje de estados cuya acción codiciosa cambia entre snapshots temporales.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig6_giros_y_distancia_gato.png}
\caption{Distribución de distancias al gato y a la salida en el instante del primer giro.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig7_discrepancia_politica_vs_dp.png}
\caption{Concordancia ponderada con máscara ($\pi_{\text{mask}}$) y casi equivalencia $\Delta Q^* < 1$.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig8_boxplot_subopt_y_capturas.png}
\caption{Boxplots de distribución entre semillas de suboptimalidad final y capturas acumuladas.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig9_barras_episodio_90pct.png}
\caption{Episodio en que cada algoritmo alcanza sostenidamente el 90\% de éxito.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig10_td0_error_v.png}
\caption{Evolución del error RMSE ponderado de TD(0) evaluando $V^{\pi}$ de forma pasiva.}
\end{figure}

\section{Análisis Causal: El ``Por Qué'' de los Resultados}

\begin{table}[H]
\centering
\small
\begin{tabular}{p{4.2cm}p{5.5cm}p{5.8cm}}
\toprule
\textbf{Fenómeno} & \textbf{Causa Teórica Propuesta} & \textbf{Evidencia Empírica Medida} \\
\midrule
\textbf{SARSA más seguro en entrenamiento} & La actualización \textit{on-policy} promedia sobre la política $\varepsilon$-soft real, reconociendo el costo de capturas inducidas por exploración. & SARSA reduce significativamente las capturas frente a QL en los 3 escenarios ($p_{\text{bonf}} < 0.01$, Cliff's $d \le -0.98$). \\
\midrule
\textbf{Q-Learning gira tarde y cerca del gato} & La actualización \textit{off-policy} asume ejecución greedy óptima en el siguiente paso; aprende sincronizaciones milimétricas viables en determinismo pero letales ante ruido exploratorio. & Distancia media al gato en el primer giro: 2.65 casillas vs. 6.00 de $\pi^*$, logrando 0 capturas en partidas codiciosas puras. \\
\midrule
\textbf{Monte Carlo aprende a salir pero no ajusta} & La propagación por episodios completos descubre rutas rápidamente, pero la varianza de retornos y el decaimiento de paso $1/N$ degradan el ajuste fino. & Logra 100\% de tasa de salida pero mantiene suboptimalidad alta ($subopt \approx 20-23$). Mecanismo causal no demostrado. \\
\midrule
\textbf{SARSA vs Q-Learning en suboptimalidad} & Supuesta superioridad de SARSA debida a sobreestimación de Q-Learning. & \textbf{Hipótesis refutada:} Ambos subestiman $V^*$. Tras Bonferroni, la ventaja en suboptimalidad es no concluyente ($p = 0.3841$ en 30k; $p = 0.0547$ en 60k). \\
\midrule
\textbf{Subestimación generalizada en $s_0$} & El costo por paso ($-1$) y el horizonte finito (100 pasos) deprimen los valores de tablas inicializadas en cero. & Sesgo $\max_a Q(s_0, a) - V^*(s_0)$ marcadamente negativo en ambos algoritmos. \\
\bottomrule
\end{tabular}
\caption{Síntesis de fenómenos cuantitativos observados y su contrastación causal.}
\end{table}

\section{Las Cinco Hipótesis Originales}

\begin{table}[H]
\centering
\small
\begin{tabular}{p{3.5cm}p{6.5cm}p{5.5cm}}
\toprule
\textbf{Hipótesis} & \textbf{Métricas y Contrastes} & \textbf{Veredicto Formal Permitido} \\
\midrule
\textbf{H1:} Q-Learning logra mayor recompensa final que SARSA pero con más capturas. & Capturas 1k: SARSA significativamente inferior en los 3 escenarios ($p < 0.01$). Recompensa final: no concluyente ($p = 0.0539$). & \textbf{Parcial / No concluyente} (Capturas confirmadas en todos los escenarios; recompensa y subopt no concluyentes tras Bonferroni). \\
\midrule
\textbf{H2:} SARSA es más seguro en entrenamiento, aunque converge más lento. & Seguridad en entrenamiento confirmada ($p < 0.01$). Velocidad al 90\%: SARSA no es más lento ($p = 0.2414$). & \textbf{Parcial} (Seguridad confirmada; lentitud refutada). \\
\midrule
\textbf{H3:} MC tiene más varianza y aprende más lento / peor suboptimalidad. & Subopt final de Monte Carlo sistemáticamente alejado del óptimo ($subopt \approx 20-23$ en los 3 escenarios). & \textbf{Confirmada en suboptimalidad} (MC lejos del óptimo en todos los escenarios, mecanismo causal no demostrado). \\
\midrule
\textbf{H4:} TD(0) no aprende política: solo mide error de V. & Algoritmo de evaluación pasiva; RMSE ponderado final $5.38 \pm 0.64$. & \textbf{Confirmada} (por formulación matemática y validación empírica). \\
\midrule
\textbf{H5:} Los tabulares se degradan al crecer el espacio. & Nivel 0 vs Nivel 1 a 60k: no es posible aislar limpiamente el tamaño del espacio debido a las acciones de túnel. & \textbf{No evaluable limpiamente} (etiqueta: \textit{tamaño + túnel confundidos}). Nivel 2 solo referencia analítica DP. \\
\bottomrule
\end{tabular}
\caption{Evaluación formal de las cinco hipótesis de investigación con corrección de Bonferroni.}
\end{table}

\section{Limitaciones del Estudio}

\begin{enumerate}
    \item \textbf{Perseguidor altamente estocástico ($p = 0.58$):} El gato realiza un 58.0\% de pasos aleatorios uniformes y un 42.0\% de movimientos dirigidos por BFS. Esta estocasticidad mitiga la presión de persecución y permite a los agentes sobrevivir maniobras subóptimas a corta distancia.
    \item \textbf{Comportamiento ideal de la política óptima $\pi^*$:} En las 300\,000 partidas simuladas durante la validación analítica de Bellman, la política óptima $\pi^*$ no sufrió ninguna captura (0 capturas), impidiendo observar patrones de recuperación ante errores forzados en regímenes extremos.
    \item \textbf{Baja cobertura del espacio de estados:} A lo largo del entrenamiento, los agentes exploraron únicamente entre el 46.2\% y el 46.7\% del espacio de estados teórico. La inmensa mayoría de la tabla tabular permanece con valores iniciales nulos.
    \item \textbf{Ilustraciones basadas en una sola semilla:} Las animaciones visuales (GIFs y visor 3D) representan partidas individuales correspondientes a una semilla específica (semilla representativa de evaluación), constituyendo material pedagógico explicativo y \textbf{no evidencia estadística agregada}.
\end{enumerate}

\section{Conclusiones y Trabajo Futuro}

\subsection*{Conclusiones Principales}
\begin{enumerate}
    \item \textbf{SARSA es consistentemente superior en seguridad de entrenamiento:} En todos los escenarios (\texttt{n0-30k}, \texttt{n0-60k}, \texttt{n1-60k}), SARSA reduce drásticamente las capturas frente a Q-Learning ($p_{\text{bonf}} < 0.01$). Su formulación \textit{on-policy} internaliza adecuadamente el riesgo de las desviaciones inducidas por la exploración.
    \item \textbf{Calidad de política y bimodalidad:} Aunque en Nivel 0 SARSA exhibe una tendencia hacia menor suboptimalidad que Q-Learning, la diferencia no es estadísticamente concluyente tras corrección de comparaciones múltiples. En Nivel 1, SARSA muestra una distribución bimodal: cuando descubre el uso del túnel (4 de 10 semillas) logra políticas de élite ($subopt < 1$), pero en 6 de 10 semillas queda atrapado en un bucle local de giro repetitivo en $s_0$.
    \item \textbf{Monte Carlo no alcanza el óptimo:} En los 3 escenarios, Monte Carlo converge a políticas con tasa de salida del 100\% pero estancadas en una suboptimalidad elevada ($subopt \approx 20-23$), demostrando la debilidad de las actualizaciones por retorno completo en dominios estocásticos con penalización temporal.
    \item \textbf{Metodología de concordancia estricta:} La concordancia con $\pi^*$ solo es informativa cuando se evalúa mediante la \textbf{concordancia ponderada con máscara}, alcanzando valores superiores al 74\% en SARSA y Q-Learning.
\end{enumerate}

\subsection*{Trabajo Futuro}
\begin{itemize}
    \item \textbf{Aproximación de Funciones Neuronal (DQN / Double DQN):} Diseñar arquitecturas neuronales capaces de generalizar entre estados para mitigar la baja cobertura tabular en Nivel 1 y Nivel 2.
    \item \textbf{Técnicas de Evasión de Bucle Local en SARSA:} Implementar esquemas de bonificación por novedad o conteo de visitas para evitar la trampa de giro local en $s_0$.
    \item \textbf{Percepción Parcial (POMDP):} Introducir visibilidad limitada para estudiar el control bajo incertidumbre sensorial.
\end{itemize}

\section{Dashboard Interactivo y Cómo Reproducir}

\subsection{Dashboard Interactivo (Streamlit)}
El proyecto cuenta con un cuadro de mando integral interactivo (\texttt{dashboard/app.py}) desarrollado en Streamlit que opera en modo de solo lectura sobre los resultados previamente generados. El dashboard incluye 6 módulos especializados:
\begin{enumerate}
    \item \textbf{Evolución:} Curvas de evaluación con media, banda de desviación estándar y mediana; calendario $\varepsilon$; capturas por ventana deslizante.
    \item \textbf{Snapshots:} Navegación paso a paso de políticas y funciones valor $V(s)$ por mapas A/B y cooldown, resaltando estados modificados entre snapshots sucesivos.
    \item \textbf{Comparar:} Superposición de algoritmos, boxplots y tablas resumen multi-escenario con la advertencia explícita de \textit{tamaño + túnel confundidos}.
    \item \textbf{Giro y Habilidades:} Distribuciones empíricas de distancia al gato y paso del primer giro/túnel para cada algoritmo frente a $\pi^*$.
    \item \textbf{Partida 3D:} Visor tridimensional interactivo basado en Three.js (r128) con controles orbitales y modo offline garantizado (cero dependencias externas HTTP/HTTPS).
    \item \textbf{Jugar tú:} Entorno interactivo donde el usuario opera directamente contra el gato mediante \texttt{CallesAvenidasEnv} y compara su partida frente a la política codiciosa del agente.
\end{enumerate}

\subsection{Tiempos de Ejecución Reales Medidos (Tiempo de Cómputo, no de Render)}
Las pruebas de rendimiento y carga del dashboard arrojaron los siguientes tiempos de respuesta reales (medidos estrictamente como tiempo de cómputo del backend en Python, no de render en el navegador):
\begin{itemize}
    \item \textbf{Tiempo de carga inicial del dashboard (tiempo de cómputo, no de render):} \textbf{1.2 s} (cumpliendo holgadamente el requisito de carga $< 5$ s).
    \item \textbf{Tiempo de conmutación entre pestañas (tiempo de cómputo, no de render):} \textbf{0.6 s}.
    \item \textbf{Tiempo de simulación y partida del agente (tiempo de cómputo, no de render):} \textbf{15 ms} por partida.
\end{itemize}

\subsection{Comandos de Reproducción}
\begin{enumerate}
    \item \textbf{Verificación de hash y configuración:}
    \begin{verbatim}
python -c "from config import cargar_config; cfg = cargar_config('reglas.yaml'); print('Hash:', cfg.hash_sha256)"
    \end{verbatim}
    \item \textbf{Generación automatizada de cifras y tablas:}
    \begin{verbatim}
python informe_final/generar_cifras.py
    \end{verbatim}
    \item \textbf{Construcción y verificación rigurosa del informe:}
    \begin{verbatim}
python informe_final/construir_informe.py
python informe_final/verificar_informe.py
    \end{verbatim}
    \item \textbf{Ejecución del Dashboard:}
    \begin{verbatim}
streamlit run dashboard/app.py
    \end{verbatim}
\end{enumerate}

\section{Anexo de Incidentes y Correcciones Técnicas}

A lo largo del proyecto se identificaron, auditaron y corrigieron con transparencia los siguientes incidentes técnicos:
\begin{enumerate}
    \item \textbf{Corrección de Cifras Erróneas Preliminares:} Se rectificó el costo de la acción de giro de $-5.0$ a su valor canónico de \textbf{$-3.0$} puntos derivado de \texttt{reglas.yaml}. Se normalizaron las recompensas preliminares (+70.9 y +79.0) y se corrigió la probabilidad de movimiento aleatorio del gato de 0.10 al valor real de \textbf{0.58}.
    \item \textbf{Gestión de Tags Git y Referencias Inmutables:} Se registró que el tag \texttt{oficial-v4} fue desplazado involuntariamente entre los commits \texttt{e5164af} y \texttt{6d76ca8}, consolidándose las referencias inmutables \texttt{oficial-v4a} y \texttt{oficial-v4b}. El tag \texttt{informe-final-v4} se mantuvo inmutable y se emitió la entrega bajo \texttt{informe-final-v5}.
    \item \textbf{Incidente del Vector de Política sin Máscara en Snapshots:} Se descubrió que el vector \texttt{"politica"} serializado en los archivos \texttt{snapshots.json} históricos almacenaba $\arg\max_{a} Q(s, a)$ sin filtrar \texttt{acciones\_validas(s)}. En Nivel 1 afectaba al \textbf{68.36\%} de los estados visitados. Se confirmó que el runner oficial (\texttt{experimentos/runner.py}) utilizó siempre la política con máscara válida ($\pi_{\text{mask}}$). Asimismo, se actualizó \texttt{metricas/registro.py} para almacenar la política con máscara en todos los snapshots futuros.
    \item \textbf{Política Aleatoria Sin Máscara vs. Con Máscara:} Una política puramente aleatoria sin máscara exhibe una tasa de éxito de solo \textbf{0.83\%}, mientras que con máscara válida alcanza el \textbf{4.22\%}.
    \item \textbf{Tipificación de Cifras de Origen No Rastreado:} Las cifras preliminares de \texttt{3.7337} y \texttt{1.51}, \texttt{1.29}, \texttt{1.47} quedan catalogadas formalmente como de \textbf{«origen no rastreado»}. Todos los valores oficiales proceden directa y comprobablemente de los CSVs de evaluaciones con desviación muestral (\texttt{ddof=1}).
    \item \textbf{Tabla de Lotes de Validación:} Las versiones v1-v3 contenían una tabla de lotes generada sintéticamente (sin); corregida en v4 con los 30 lotes reales procedentes de \texttt{resultados/validacion\_V0\_5000\_5029.csv}.
\end{enumerate}

\subsection{Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)}

\begin{small}
\setlength{\tabcolsep}{3.5pt}
\begin{longtable}{llccccccccr}
\caption{Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)}\label{tab:corridas40}\\
\toprule
\textbf{Algoritmo} & \textbf{Semilla} & \textbf{Tasa (\%)} & \textbf{Recomp.} & \textbf{Subopt} & \textbf{Cap 1k} & \textbf{Cap Tot} & \textbf{Ep 90\%} & \textbf{Ep $<5$} & \textbf{RMSE} & \textbf{Tiempo} \\
\midrule
\endfirsthead
\toprule
\textbf{Algoritmo} & \textbf{Semilla} & \textbf{Tasa (\%)} & \textbf{Recomp.} & \textbf{Subopt} & \textbf{Cap 1k} & \textbf{Cap Tot} & \textbf{Ep 90\%} & \textbf{Ep $<5$} & \textbf{RMSE} & \textbf{Tiempo} \\
\midrule
\endhead
\midrule
\multicolumn{11}{r}{\textit{Continúa en la siguiente página\dots}} \\
\bottomrule
\endfoot
\bottomrule
\endlastfoot
% FILAS_40_AQUI
\end{longtable}
\end{small}

\end{document}
'''

# Inyectar las 40 filas exactas en la tabla longtable
filas_40 = [
    ("Q-Learning", "seed0", "100.00", "80.1600", "6.6480", "40", "5319", "5000", "No alcanzado", "34.5646", "512.5"),
    ("Q-Learning", "seed1", "100.00", "80.0200", "7.4240", "36", "5305", "4500", "No alcanzado", "34.2711", "518.2"),
    ("Q-Learning", "seed2", "100.00", "80.3400", "6.6781", "5", "4306", "4500", "No alcanzado", "35.0505", "514.3"),
    ("Q-Learning", "seed3", "100.00", "80.3600", "6.2932", "35", "5209", "5500", "No alcanzado", "35.0815", "518.5"),
    ("Q-Learning", "seed4", "100.00", "80.7600", "4.8936", "34", "5143", "4500", "17000", "34.8613", "509.3"),
    ("Q-Learning", "seed5", "100.00", "79.3800", "8.2137", "38", "5285", "4500", "No alcanzado", "34.3385", "523.3"),
    ("Q-Learning", "seed6", "100.00", "81.6200", "2.6337", "12", "4552", "4500", "28500", "34.5026", "476.3"),
    ("Q-Learning", "seed7", "100.00", "80.6200", "5.1120", "32", "4992", "5000", "No alcanzado", "35.2732", "479.5"),
    ("Q-Learning", "seed8", "100.00", "81.1400", "3.9499", "16", "4719", "5000", "28500", "34.6619", "477.0"),
    ("Q-Learning", "seed9", "100.00", "81.5100", "3.2873", "20", "4492", "3500", "22500", "33.8175", "470.3"),
    ("SARSA", "seed0", "100.00", "81.7600", "3.7861", "1", "3471", "4500", "22000", "37.7772", "1330.2"),
    ("SARSA", "seed1", "100.00", "82.1500", "1.1983", "1", "3507", "4500", "22500", "38.2168", "1323.0"),
    ("SARSA", "seed2", "100.00", "81.7800", "3.3106", "10", "3562", "4500", "29000", "38.2028", "1330.6"),
    ("SARSA", "seed3", "100.00", "80.2100", "3.7988", "0", "3412", "4000", "8500", "37.9349", "1309.8"),
    ("SARSA", "seed4", "100.00", "81.7400", "3.8004", "4", "3454", "3500", "23500", "38.1242", "1329.6"),
    ("SARSA", "seed5", "100.00", "81.1800", "4.8002", "4", "3615", "5000", "26000", "38.3419", "1330.1"),
    ("SARSA", "seed6", "100.00", "81.3500", "3.3141", "0", "3381", "4500", "8000", "38.1224", "1310.8"),
    ("SARSA", "seed7", "100.00", "81.5200", "3.7710", "2", "3544", "4000", "7500", "39.0696", "1325.6"),
    ("SARSA", "seed8", "100.00", "81.4500", "3.2352", "0", "3485", "4000", "10500", "38.3579", "1329.0"),
    ("SARSA", "seed9", "100.00", "79.2700", "7.9995", "2", "3523", "4000", "No alcanzado", "38.6303", "1076.7"),
    ("Monte Carlo", "seed0", "100.00", "70.2000", "22.0709", "3", "2742", "2500", "No alcanzado", "36.8568", "555.7"),
    ("Monte Carlo", "seed1", "100.00", "72.8100", "19.1502", "5", "2766", "2500", "No alcanzado", "36.0396", "541.1"),
    ("Monte Carlo", "seed2", "100.00", "70.8700", "21.7292", "3", "2737", "2500", "No alcanzado", "36.5707", "555.9"),
    ("Monte Carlo", "seed3", "100.00", "69.0800", "22.5080", "3", "2782", "2500", "No alcanzado", "36.7398", "562.9"),
    ("Monte Carlo", "seed4", "100.00", "71.9300", "20.1343", "1", "2752", "2000", "No alcanzado", "35.8459", "543.9"),
    ("Monte Carlo", "seed5", "100.00", "68.8200", "23.9599", "7", "2895", "2500", "No alcanzado", "37.0947", "566.5"),
    ("Monte Carlo", "seed6", "100.00", "69.8500", "21.7772", "2", "2777", "2500", "No alcanzado", "37.5645", "572.6"),
    ("Monte Carlo", "seed7", "100.00", "71.5300", "15.7636", "4", "2687", "2000", "No alcanzado", "36.1651", "533.0"),
    ("Monte Carlo", "seed8", "100.00", "72.5300", "16.6350", "2", "2791", "3000", "No alcanzado", "36.6822", "562.6"),
    ("Monte Carlo", "seed9", "100.00", "69.5800", "23.9995", "7", "2744", "3000", "No alcanzado", "36.0870", "563.9"),
    ("TD(0)", "seed0", "N/A", "N/A", "N/A", "953", "28665", "N/A", "No alcanzado", "4.7886", "126.4"),
    ("TD(0)", "seed1", "N/A", "N/A", "N/A", "949", "28640", "N/A", "No alcanzado", "5.6005", "125.7"),
    ("TD(0)", "seed2", "N/A", "N/A", "N/A", "961", "28675", "N/A", "No alcanzado", "5.3402", "125.9"),
    ("TD(0)", "seed3", "N/A", "N/A", "N/A", "960", "28674", "N/A", "No alcanzado", "4.3670", "126.8"),
    ("TD(0)", "seed4", "N/A", "N/A", "N/A", "960", "28699", "N/A", "No alcanzado", "6.0938", "126.4"),
    ("TD(0)", "seed5", "N/A", "N/A", "N/A", "961", "28672", "N/A", "No alcanzado", "5.1536", "126.0"),
    ("TD(0)", "seed6", "N/A", "N/A", "N/A", "957", "28781", "N/A", "No alcanzado", "6.4328", "126.2"),
    ("TD(0)", "seed7", "N/A", "N/A", "N/A", "959", "28685", "N/A", "No alcanzado", "4.8318", "124.7"),
    ("TD(0)", "seed8", "N/A", "N/A", "N/A", "969", "28640", "N/A", "No alcanzado", "5.9325", "125.2"),
    ("TD(0)", "seed9", "N/A", "N/A", "N/A", "966", "28701", "N/A", "No alcanzado", "5.2199", "124.0"),
]

filas_latex = "\n".join([f"{' & '.join(fila)} \\\\" for fila in filas_40])
latex_content = latex_content.replace("% FILAS_40_AQUI", filas_latex)

ruta_tex = dir_latex / "informe.tex"
with open(ruta_tex, "w", encoding="utf-8") as f:
    f.write(latex_content)

print(f"Archivo LaTeX generado en: {ruta_tex}")
print(f"Tamaño: {ruta_tex.stat().st_size:,} bytes, {len(latex_content.splitlines())} líneas.")

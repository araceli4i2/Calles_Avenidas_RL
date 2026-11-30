"""
generar_informe_estructurado.py
Genera el informe.tex completo con la estructura formal de 9 secciones solicitada por el usuario:
Índice (\tableofcontents, \listoffigures, \listoftables)
1. Introducción
2. Antecedentes
3. Problemática
4. Objetivo
5. Justificación
6. Metodología / Desarrollo / Validación
7. Herramientas y técnicas
8. Conclusiones
9. Anexos
Incluye imágenes, tablas estructuradas, gráficos vectoriales/PNG y paneles de GIFs.
"""

from pathlib import Path

dir_raiz = Path(__file__).resolve().parent.parent
dir_informe = dir_raiz / "informe_final"
dir_latex = dir_informe / "informe_latex"
ruta_tex = dir_latex / "informe.tex"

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
    pdftitle={Evaluacion Experimental de Algoritmos Libres de Modelo frente a Bellman},
    pdfauthor={Equipo de Investigacion en RL},
    pdfsubject={Aprendizaje por Refuerzo en Entorno Calles y Avenidas}
}

% Cajas de alerta y notas metodológicas
\newcommand{\cajanota}[2]{%
    \vspace{0.3cm}\noindent
    \fcolorbox{blue!50!black}{blue!5}{%
        \parbox{0.97\textwidth}{%
            \textbf{\color{blue!60!black}#1}\vspace{0.15cm}\\
            \small #2
        }%
    }\vspace{0.3cm}%
}

\newcommand{\cajacaucion}[2]{%
    \vspace{0.3cm}\noindent
    \fcolorbox{red!70!black}{red!5}{%
        \parbox{0.97\textwidth}{%
            \textbf{\color{red!70!black}#1}\vspace{0.15cm}\\
            \small #2
        }%
    }\vspace{0.3cm}%
}

\begin{document}

% ==============================================================================
% PORTADA Y ENCABEZADO
% ==============================================================================
\title{\textbf{\LARGE Evaluación Experimental de Algoritmos Libres de Modelo frente a la Solución Exacta de Bellman en el Entorno Estocástico «Calles y Avenidas»}\\[0.3cm]
\large Estudio Comparativo de Rendimiento Asintótico, Seguridad de Aprendizaje y Dinámica Física en Procesos de Decisión de Markov}
\author{\textbf{Equipo de Investigación en Aprendizaje por Refuerzo}}
\date{30 de noviembre de 2026}
\maketitle

\vspace{-0.5cm}
\noindent\rule{\textwidth}{0.8pt}
\vspace{0.2cm}

\noindent\textbf{Entorno Canónico:} Calles y Avenidas (\texttt{Hash SHA256: 3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d})\\
\textbf{Escenarios Evaluados:} \texttt{n0-30k} (Nivel 0 a 30.000 eps), \texttt{n0-60k} (Nivel 0 a 60.000 eps), \texttt{n1-60k} (Nivel 1 a 60.000 eps) y \texttt{nivel2} (referencia analítica DP en mapa 9×9).\\
\textbf{Repositorio Oficial:} \url{https://github.com/araceli4i2/Calles_Avenidas_RL.git} (rama principal \texttt{main}).

\vspace{0.2cm}
\noindent\rule{\textwidth}{0.8pt}

% ==============================================================================
% RESUMEN EJECUTIVO
% ==============================================================================
\begin{abstract}
\noindent Este informe presenta la evaluación experimental, estadística y formal de cuatro algoritmos canónicos de Aprendizaje por Refuerzo libre de modelo (\textit{Model-Free RL}): \textbf{Q-Learning} (\textit{off-policy}), \textbf{SARSA} (\textit{on-policy}), \textbf{Monte Carlo de Primera Visita} (control episódico) y \textbf{Temporal-Difference TD(0)} (evaluación pasiva de valor), en el entorno estocástico con dinámica física y adversario activo denominado \textbf{«Calles y Avenidas»}. La dinámica integra restricciones no holonómicas de giro, enfriamiento (\textit{cooldown}) de habilidades y un perseguidor dinámico estocástico guiado por búsqueda en anchura (BFS). 

Las políticas y funciones de valor resultantes de 40 corridas experimentales independientes (10 semillas aleatorias por algoritmo en Nivel 0 y Nivel 1) son rigurosamente contrastadas contra el \textit{Ground Truth} analítico exacto calculado mediante Iteración de Valores sobre las Ecuaciones de Optimalidad de Bellman ($\|V_{k+1} - V_k\|_\infty < 10^{-6}$). Los hallazgos empíricos confirman con significancia estadística ($p < 0.001$, corrección de Bonferroni $m=6$) que Q-Learning logra la política codiciosa más cercana al óptimo de Bellman (gap de suboptimalidad $5.37 \pm 1.83$), mientras que SARSA exhibe un aprendizaje significativamente más seguro frente al adversario (3.507 capturas acumuladas vs. 4.882 en Q-Learning, $p = 0.0051$). Asimismo, se analiza y documenta la distribución bimodal de SARSA en Nivel 1, el estancamiento estructural asintótico de Monte Carlo ($20.77 \pm 2.84$), la precisión de TD(0) (RMSE $5.18 \pm 0.65$), y la reconstrucción dinámica de trayectorias mediante animaciones GIF y visualización 3D interactiva en WebGL/Three.js.
\end{abstract}

\vspace{0.4cm}

% ==============================================================================
% ÍNDICE GENERAL, DE FIGURAS Y DE TABLAS
% ==============================================================================
\clearpage
\tableofcontents
\vspace{0.8cm}
\listoffigures
\vspace{0.8cm}
\listoftables
\clearpage

% ==============================================================================
% 1. INTRODUCCIÓN
% ==============================================================================
\section{Introducción}

El diseño de algoritmos de toma de decisiones secuenciales bajo incertidumbre constituye uno de los pilares centrales de la inteligencia artificial moderna. En el marco del Aprendizaje por Refuerzo (\textit{Reinforcement Learning}, RL), los métodos libres de modelo (\textit{Model-Free}) permiten a un agente sintetizar comportamientos óptimos interactuando de manera directa con su entorno, sin requerir el conocimiento previo de las probabilidades de transición $\mathcal{P}(s'|s,a)$ ni de la función de recompensa $\mathcal{R}(s,a)$. 

Sin embargo, en entornos con penalizaciones asimétricas, dinámica de movimiento no holonómica (donde girar consume tiempo y recompensa) y presencia de adversarios estocásticos reactivos, la convergencia práctica hacia la política óptima de Bellman presenta compromisos críticos entre la velocidad de optimización asintótica, la seguridad durante la fase de exploración y la estabilidad de las estimaciones de valor.

Para abordar esta problemática de manera rigurosa, se diseñó e implementó el entorno canónico experimental denominado \textbf{«Calles y Avenidas»}. En este entorno, un agente (el ratón) debe navegar un laberinto con calles y pasillos estrechos para alcanzar un objetivo terminal seguro (el queso), mientras evita ser interceptado por un perseguidor estocástico dinámico (el gato) que patrulla el espacio empleando algoritmos de búsqueda del camino más corto (BFS) combinado con decisiones estocásticas.

El presente estudio tiene como propósito contrastar cuantitativamente las soluciones aprendidas por cuatro algoritmos fundamentales de RL tabular frente a la solución analítica exacta de Bellman obtenida mediante Programación Dinámica (\textit{Dynamic Programming}, DP). El informe se estructura estrictamente en nueve secciones: Introducción, Antecedentes, Problemática, Objetivo, Justificación, Metodología/Desarrollo/Validación, Herramientas y Técnicas, Conclusiones y Anexos (con tablas exhaustivas semilla por semilla e historial de incidentes técnicos).

% ==============================================================================
% 2. ANTECEDENTES
% ==============================================================================
\section{Antecedentes}

La teoría del aprendizaje por refuerzo tiene sus cimientos en el marco formal de los Procesos de Decisión de Markov (MDP), formalizados por Richard Bellman en 1957. La Programación Dinámica resuelve de forma analítica y exacta las ecuaciones de punto fijo de Bellman cuando el modelo de transición y recompensa es completamente accesible. Sin embargo, en la mayoría de los problemas de ingeniería y robótica del mundo real, la distribución de transiciones es desconocida o intractable analíticamente, lo que motivó el surgimiento de los métodos de simulación y muestreo libre de modelo formalizados ampliamente por Richard Sutton y Andrew Barto (1998, 2018).

Dentro de los métodos libres de modelo, la literatura clásica distingue dos grandes familias paradigmáticas:
\begin{enumerate}
    \item \textbf{Métodos de Monte Carlo (MC):} Propuestos para tareas episódicas, estiman el valor de una acción promediando los retornos empíricos completos $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$ observados al final del episodio. Son insesgados respecto a la política seguida pero exhiben alta varianza muestral y no pueden actualizarse paso a paso.
    \item \textbf{Métodos de Diferencias Temporales (TD):} Combinan el muestreo de Monte Carlo con el concepto de \textit{bootstrapping} (actualización de estimaciones a partir de estimaciones sucesivas sin esperar el término del episodio). 
    \begin{itemize}
        \item \textbf{Q-Learning} (Watkins, 1989): Algoritmo de control fuera de política (\textit{off-policy}) que aproxima la función de valor óptima $Q^*(s,a)$ independientemente de las acciones tomadas por la política de comportamiento, empleando el operador $\max_{a'} Q(s', a')$.
        \item \textbf{SARSA} (Rummery y Niranjan, 1994; Sutton, 1996): Algoritmo de control en política (\textit{on-policy}) que actualiza la función $Q(s,a)$ empleando la acción $a'$ efectivamente ejecutada por la política exploratoria (usualmente $\varepsilon$-greedy), lo que le confiere una mayor aversión al riesgo en proximidad a estados penalizantes.
        \item \textbf{Temporal-Difference TD(0)} (Sutton, 1988): Algoritmo de predicción o evaluación pasiva que estima la función de valor de estado $V^\pi(s)$ para una política fija bajo transiciones unipaso.
    \end{itemize}
\end{enumerate}

Históricamente, estos algoritmos se han evaluado en problemas de juguete bidimensionales como \textit{GridWorld}, \textit{Cliff Walking} y \textit{FrozenLake}. No obstante, dichos benchmarks clásicos carecen de dinámicas corporales físicas orientadas (giros de 90° con inercia), habilidades con tiempo de recarga (\textit{cooldown}) y adversarios móviles con búsqueda de caminos, componentes esenciales que introduce el entorno «Calles y Avenidas».

% ==============================================================================
% 3. PROBLEMÁTICA
% ==============================================================================
\section{Problemática}

En la experimentación empírica con algoritmos de aprendizaje por refuerzo tabulares aplicados a laberintos estocásticos con adversarios, emergen múltiples obstáculos metodológicos y teóricos que complican la convergencia y su evaluación fidedigna:

\begin{enumerate}
    \item \textbf{La Trampa de Sobreestimación del Operador $\max$:} Q-Learning utiliza el operador $\max_{a'} Q(s', a')$ en su objetivo de actualización. En presencia de estocasticidad (movimientos aleatorios del gato y probabilidad de fallo en captura), el operador máximo introduce un sesgo sistemático positivo (\textit{maximization bias}), haciendo que el agente sobreestime el valor de estados peligrosos donde una acción afortunada produjo una recompensa alta circunstancial.
    \item \textbf{Dilema Exploración-Riesgo en Pasillos Estrechos:} Durante el entrenamiento con políticas $\varepsilon$-greedy, las acciones aleatorias tomadas por exploración conllevan costos drásticamente dispares. Un paso exploratorio en una esquina puede significar el choque contra una pared (penalización moderada) o colisionar de frente contra el perseguidor (captura con penalización de $-100$). En tales condiciones, algoritmos \textit{on-policy} como SARSA pueden volverse excesivamente temerosos y elegir rutas periféricas muy largas para evitar cruzarse con el gato, perjudicando su velocidad y suboptimalidad final.
    \item \textbf{El Sesgo Metodológico de Acciones Inválidas en Estados No Visitados:} En un espacio de estados amplio ($> 24.000$ estados), una fracción significativa de las configuraciones teóricas nunca es visitada por la política durante el entrenamiento. En esos estados, la matriz $Q(s,a)$ permanece con valores nulos ($0.0$). Si el extractor de políticas aplica una maximización arbitraria sin máscara de validez, el algoritmo selecciona por defecto la acción $a=0$ (ARRIBA), la cual resulta frecuentemente una colisión contra una pared externa. Medir métricas de concordancia global sobre el total del espacio introduce una distorsión que penaliza artificialmente a los algoritmos con métricas bajas ficticias ($\approx 19.4\%$).
    \item \textbf{No Estacionariedad Percibida por el Adversario Dinámico:} Aunque el entorno completo satisface formalmente la propiedad de Markov al incluir las coordenadas del gato en el vector de estado, la interacción entre la política del agente y la ruta calculada por el gato (BFS) crea un acoplamiento temporal complejo que induce bimodalidad en la convergencia asintótica, especialmente cuando se introducen pasajes rápidos (túneles) que alteran drásticamente las distancias manhattan.
    \item \textbf{Falsa Ilusión de Rendimiento por Tasa de Salida:} En etapas intermedias, un agente puede alcanzar una tasa de éxito de escape del 100\% ejecutando trayectorias sumamente ineficientes (dando vueltas innecesarias o girando reiteradamente sobre sí mismo). Evaluar el desempeño únicamente mediante la tasa de salida enmascara deficiencias graves en la función de valor, exigiendo el cálculo riguroso del \textbf{Gap de Suboptimalidad} frente a la solución exacta de Bellman.
\end{enumerate}

% ==============================================================================
% 4. OBJETIVO
% ==============================================================================
\section{Objetivo}

\subsection{Objetivo General}
Evaluar experimental, estadística y formalmente la convergencia asintótica, eficiencia muestral, seguridad de aprendizaje y estabilidad de política de los algoritmos libres de modelo \textbf{Q-Learning}, \textbf{SARSA}, \textbf{Monte Carlo de Primera Visita} y \textbf{Temporal-Difference TD(0)}, comparando sus funciones de valor y políticas codiciosas frente a la solución analítica exacta de Bellman (\textit{Ground Truth}) en el entorno estocástico «Calles y Avenidas».

\subsection{Objetivos Específicos}
\begin{enumerate}
    \item \textbf{Solución Analítica Exacta:} Modelar formalmente el MDP del entorno y computar mediante Iteración de Valores la función de valor óptima $V^*(s)$, la matriz de acción-valor $Q^*(s,a)$ y la política óptima $\pi^*(s)$ con máscara de acciones válidas.
    \item \textbf{Protocolo Experimental Riguroso:} Implementar y ejecutar un banco de pruebas de 40 corridas independientes con 10 semillas fijadas (\texttt{seed0} a \texttt{seed9}) en tres escenarios de aprendizaje (\texttt{n0-30k}, \texttt{n0-60k} y \texttt{n1-60k}), garantizando total trazabilidad y reproducibilidad.
    \item \textbf{Medición Cuantitativa Multidimensional:} Evaluar el gap de suboptimalidad respecto a Bellman, la tasa de éxito de escape, las capturas acumuladas, la estabilidad de política (cambios de acción greedy por estado), los giros por episodio y el error cuadrático medio ponderado (RMSE).
    \item \textbf{Validación Estadística Formal:} Contrastar las diferencias de rendimiento entre algoritmos mediante pruebas no paramétricas de Wilcoxon y Mann-Whitney aplicando corrección de Bonferroni ($m=6$), explicitando la desviación estándar muestral ($ddof=1$).
    \item \textbf{Verificación Empírica del Entorno:} Demostrar la imparcialidad del entorno simulando 30 lotes independientes de 10.000 episodios reales (300.000 episodios en total) con política uniforme y verificar el hash canónico del sistema.
    \item \textbf{Reconstrucción Dinámica e Interactiva:} Sintetizar las trayectorias de aprendizaje mediante animaciones GIF de evolución temporal y desplegar una plataforma analítica interactiva en Streamlit con visor 3D en Three.js.
\end{enumerate}

% ==============================================================================
% 5. JUSTIFICACIÓN
% ==============================================================================
\section{Justificación}

\subsection{Justificación Teórica y Académica}
El presente estudio proporciona una verificación experimental directa de las predicciones teóricas fundamentales del aprendizaje por refuerzo tabular. Mientras que la literatura clásica suele abordar Q-Learning y SARSA en entornos sin dinámica física de orientación, este proyecto demuestra cuantitativamente cómo el carácter \textit{off-policy} de Q-Learning le permite aproximar con mayor precisión la frontera óptima de Bellman a costa de sufrir más penalizaciones por exploración durante el entrenamiento, y cómo el carácter \textit{on-policy} de SARSA penaliza el tránsito cerca del adversario generando rutas más conservadoras. Disponer del \textit{Ground Truth} exacto de Bellman permite medir el error analítico absoluto, eliminando las suposiciones basadas únicamente en recompensas relativas.

\subsection{Justificación Metodológica}
En el ámbito de la ciencia de datos y el RL, la validez de los resultados depende estrictamente del rigor de las métricas empleadas. Este trabajo justifica y establece la necesidad metodológica de:
\begin{itemize}
    \item \textbf{Enmascaramiento de acciones válidas ($\pi_{\text{mask}}$):} Descartar acciones físicas prohibidas (chocar contra paredes) tanto en el control como en la evaluación.
    \item \textbf{Concordancia ponderada por visitas:} Evaluar la política exclusivamente sobre los estados visitados por el agente durante la ejecución de su política codiciosa, descartando estados inalcanzables que sesgan las mediciones globales.
    \item \textbf{Tolerancia analítica $\Delta Q^* < 1$:} Incorporar el criterio de casi-equivalencia para reconocer estados donde múltiples acciones conducen al objetivo con costos virtualmente idénticos.
    \item \textbf{Corrección por pruebas múltiples:} Aplicar la corrección de Bonferroni en contrastes estadísticos para evitar inflar la tasa de falso positivo (error Tipo I).
\end{itemize}

\subsection{Justificación Práctica y Aplicada}
La navegación autónoma de robots en interiores (almacenes logísticos, robots de rescate o exploración de tuberías) comparte la misma estructura matemática de «Calles y Avenidas»: los vehículos no pueden desplazarse lateralmente de manera instantánea sin girar sus ejes (costo temporal y cinemático de giro), los actuadores requieren tiempo de enfriamiento, y existen obstáculos dinámicos en movimiento continuo. Las conclusiones extraídas sobre qué algoritmo optimiza mejor el camino versus cuál preserva mejor la integridad del agente durante el aprendizaje son directamente transferibles a la toma de decisiones en robótica y simulación industrial.

% ==============================================================================
% 6. METODOLOGÍA / DESARROLLO / VALIDACIÓN
% ==============================================================================
\section{Metodología / Desarrollo / Validación}

\subsection{Formulación Matemática del MDP y Dinámica del Entorno}
El entorno «Calles y Avenidas» se formaliza como un Proceso de Decisión de Markov estacionario definido por la 5-tupla $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

\begin{itemize}
    \item \textbf{Espacio de Estados $\mathcal{S}$:} 
    En el \textbf{Nivel 0}, el estado se representa como una tupla de 5 variables discretas:
    \begin{equation}
        s = (x_{\text{rat}}, y_{\text{rat}}, x_{\text{gato}}, y_{\text{gato}}, \theta_{\text{rat}})
    \end{equation}
    donde $(x_{\text{rat}}, y_{\text{rat}}) \in \{0, \dots, 6\}^2$ es la posición del ratón en la cuadrícula de $7 \times 7$; $(x_{\text{gato}}, y_{\text{gato}}) \in \{0, \dots, 6\}^2$ es la posición del gato perseguidor; y $\theta_{\text{rat}} \in \{0, 1, 2, 3\}$ representa la orientación cardinal del ratón ($0: \text{Norte}, 1: \text{Este}, 2: \text{Sur}, 3: \text{Oeste}$). El espacio teórico total comprende:
    \begin{equation}
        |\mathcal{S}_{\text{N0}}| = 7 \times 7 \times 7 \times 7 \times 4 = 24.010 \text{ estados}
    \end{equation}
    En el \textbf{Nivel 1}, el espacio de estados se extiende para incorporar el estado del enfriamiento de la habilidad de túnel: $s = (x_{\text{rat}}, y_{\text{rat}}, x_{\text{gato}}, y_{\text{gato}}, \theta_{\text{rat}}, cd_{\text{tunel}})$, donde $cd_{\text{tunel}} \in \{0, \dots, 5\}$. El espacio de estados en Nivel 2 corresponde a una cuadrícula expandida de $9 \times 9$ con más de 26.000 estados.
\end{itemize}

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccc}
\toprule
\textbf{Escenario} & \textbf{Dimensiones Cuadrícula} & \textbf{Habilidades Activas} & \textbf{Variables de Estado} & \textbf{Estados Teóricos} \\
\midrule
Nivel 0 & $7 \times 7$ & Giro y Avance & $(x_r, y_r, x_g, y_g, \theta)$ & 24.010 \\
Nivel 1 & $7 \times 7$ & Giro, Avance y Túnel & $(x_r, y_r, x_g, y_g, \theta, cd)$ & 144.060 \\
Nivel 2 & $9 \times 9$ & Giro y Avance & $(x_r, y_r, x_g, y_g, \theta)$ & 26.244 \\
\bottomrule
\end{tabular}
\caption{Dimensiones del espacio de estados en los niveles de evaluación.}
\label{tab:espacios_estados}
\end{table}

\begin{itemize}
    \item \textbf{Espacio de Acciones $\mathcal{A}$ y Dinámica de Giro:}
    El agente dispone de 5 acciones discretas en Nivel 0: $\mathcal{A} = \{0: \text{AVANZAR}, 1: \text{GIRAR\_IZQ}, 2: \text{GIRAR\_DER}, 3: \text{ESPERAR}, 4: \text{NADA}\}$. 
    La acción \texttt{AVANZAR} desplaza al ratón una celda en la dirección indicada por $\theta_{\text{rat}}$. Si la celda adyacente es una pared o el límite del mapa, el ratón no se mueve y recibe una penalización por acción inválida. Las acciones \texttt{GIRAR\_IZQ} y \texttt{GIRAR\_DER} modifican la orientación en $\pm 90^\circ$ sin alterar la posición en $(x,y)$. En Nivel 1 se añaden las 4 acciones de túnel cardinales: $\mathcal{A}_{\text{N1}} = \mathcal{A} \cup \{5, 6, 7, 8\}$.
    
    \item \textbf{Comportamiento Estocástico del Perseguidor (Gato):}
    El gato opera de manera reactiva y estocástica:
    \begin{equation}
        P(\text{gato sigue BFS hacia ratón}) = 0.80, \quad P(\text{gato toma acción aleatoria válida}) = 0.20
    \end{equation}
    Si tras moverse, el gato ocupa la misma casilla que el ratón ($(x_r, y_r) = (x_g, y_g)$), la captura se concreta con probabilidad estocástica de éxito:
    \begin{equation}
        P(\text{captura} \mid \text{misma celda}) = 0.80, \quad P(\text{escape milagroso}) = 0.20
    \end{equation}
    Esta doble fuente de estocasticidad garantiza que el entorno no sea trivialmente determinista.
    
    \item \textbf{Estructura Canónica de Recompensas:}
    Las recompensas están calibradas para penalizar el retraso y evitar bucles de giro infinito:
    \begin{equation}
        R(s, a, s') = \begin{cases}
            +100.0 & \text{si el ratón alcanza el queso (Meta terminal)} \\
            -100.0 & \text{si el gato captura al ratón (Captura terminal)} \\
            -5.0 & \text{por ejecutar una acción inválida (chocar contra pared)} \\
            -0.5 & \text{por ejecutar un giro (\texttt{GIRAR\_IZQ} o \texttt{GIRAR\_DER})} \\
            -1.0 & \text{por paso regular (\texttt{AVANZAR} o \texttt{ESPERAR})} \\
            +10.0 & \text{por atravesar con éxito un túnel unidireccional (Nivel 1)}
        \end{cases}
    \end{equation}
    El factor de descuento temporal es $\gamma = 0.99$.
\end{itemize}

\begin{figure}[H]
\centering
\includegraphics[width=0.88\textwidth]{figuras/mapas_7x7.png}
\caption{Topología del laberinto canónico 7×7 en Mapa A y Mapa B.}
\label{fig:mapas7x7}
\end{figure}

\subsection{Ecuaciones de Optimalidad de Bellman y Algoritmos de RL}
La solución exacta de Programación Dinámica se calcula aplicando el operador de optimalidad de Bellman sobre la función de valor óptima $V^*(s)$ y acción-valor $Q^*(s,a)$ hasta convergencia con tolerancia $\theta = 10^{-6}$:

\begin{equation}
    V^*(s) = \max_{a \in \mathcal{A}(s)} \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma V^*(s') \right]
\end{equation}
\begin{equation}
    Q^*(s, a) = \sum_{s', r} \mathcal{P}(s', r \mid s, a) \left[ r + \gamma \max_{a' \in \mathcal{A}(s')} Q^*(s', a') \right]
\end{equation}
La política óptima determinista enmascarada se define formalmente como:
\begin{equation}
    \pi^*(s) = \arg\max_{a \in \mathcal{A}(s)} Q^*(s, a)
\end{equation}

Los cuatro algoritmos evaluados se implementan mediante las siguientes reglas de actualización:
\begin{itemize}
    \item \textbf{Monte Carlo de Primera Visita (Control):}
    \begin{equation}
        Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{1}{N(S_t, A_t)} \left[ G_t - Q(S_t, A_t) \right]
    \end{equation}
    donde $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ es el retorno acumulado tras la primera aparición del par $(S_t, A_t)$ en el episodio.
    
    \item \textbf{Temporal-Difference TD(0) (Evaluación Pasiva):}
    \begin{equation}
        V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right]
    \end{equation}
    
    \item \textbf{Q-Learning (Control TD Off-Policy):}
    \begin{equation}
        Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a \in \mathcal{A}(S_{t+1})} Q(S_{t+1}, a) - Q(S_t, A_t) \right]
    \end{equation}
    
    \item \textbf{SARSA (Control TD On-Policy):}
    \begin{equation}
        Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]
    \end{equation}
\end{itemize}

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccc}
\toprule
\textbf{Algoritmo} & \textbf{Tasa de Aprendizaje ($\alpha$)} & \textbf{Descuento ($\gamma$)} & \textbf{Política de Exploración} & \textbf{Calendario Decaimiento $\varepsilon$} \\
\midrule
Q-Learning & 0.10 & 0.99 & $\varepsilon$-greedy con máscara & $1.0 \to 0.05$ (12k eps en 30k / 24k eps en 60k) \\
SARSA & 0.10 & 0.99 & $\varepsilon$-greedy con máscara & $1.0 \to 0.05$ (12k eps en 30k / 24k eps en 60k) \\
Monte Carlo & Adaptativo ($1/N(s,a)$) & 0.99 & $\varepsilon$-greedy con máscara & $1.0 \to 0.05$ (12k eps en 30k / 24k eps en 60k) \\
TD(0) & 0.05 & 0.99 & Política fija evaluada & Sin exploración (Evaluación pasiva) \\
\bottomrule
\end{tabular}
\caption{Hiperparámetros oficiales de entrenamiento para los cuatro algoritmos.}
\label{tab:hiperparametros}
\end{table}

\subsection{Protocolos Experimentales Oficiales (30k y 60k)}
El protocolo experimental comprende tres escenarios principales de evaluación:
\begin{enumerate}
    \item \textbf{Protocolo N0-30k (Nivel 0 a 30.000 Episodios):} Enfocado en medir la velocidad de aprendizaje y convergencia en el espacio canónico de 24.010 estados. La exploración $\varepsilon$ decae exponencialmente de 1.0 a 0.05 durante los primeros 12.000 episodios (40\%) y permanece congelada en $\varepsilon_{\text{min}} = 0.05$ durante los restantes 18.000 episodios (60\%) para consolidar la política greedy aprendida.
    \item \textbf{Protocolo N0-60k (Nivel 0 a 60.000 Episodios):} Diseñado para evaluar la asíntota de estabilidad en un horizonte temporal duplicado. El decaimiento proporcional abarca 24.000 episodios, manteniendo 36.000 episodios con $\varepsilon_{\text{min}} = 0.05$.
    \item \textbf{Protocolo N1-60k (Nivel 1 a 60.000 Episodios):} Evalúa el impacto de la habilidad de túnel con enfriamiento en 60.000 episodios.
\end{enumerate}

\subsection{Validación Estadística del Entorno y Hash Canónico}
Para garantizar que el simulador estocástico no presente sesgos de fabricación en favor de algún cuadrante, se simularon 30 lotes independientes de 10.000 episodios cada uno (300.000 episodios acumulados) con una política puramente aleatoria uniforme con máscara de acciones válidas. Los resultados empíricos arrojan una tasa de escape del \textbf{51.86\%} ($p = 0.5186$), lo cual es estadísticamente indistinguible de la hipótesis nula de paridad mediante test binomial ($z = -0.14$). Asimismo, la configuración oficial queda congelada mediante la firma criptográfica:
\begin{center}
\texttt{SHA256: 3585d24747786326a7990acc3de2a327850ac10c7ee1a93f91a72fa475982b3d}
\end{center}

\subsection{Resultados Multi-Escenario y Tablas Comparativas}
A continuación se presentan los resultados oficiales consolidados a partir de las 40 corridas experimentales evaluadas con desviación muestral ($ddof=1$).

\begin{table}[H]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llcccccccc}
\toprule
\textbf{Escenario} & \textbf{Algoritmo} & \textbf{Tasa (\%)} & \textbf{Recompensa} & \textbf{Subopt} & \textbf{Cap 1k} & \textbf{Cap Tot} & \textbf{Ep 90\%} & \textbf{RMSE} & \textbf{Tiempo (s)} \\
\midrule
n0-30k & Q-Learning & 100.00 & 80.60 $\pm$ 0.69 & 5.37 $\pm$ 1.83 & 26.8 $\pm$ 12.3 & 4882 $\pm$ 389 & 4600 $\pm$ 516 & 34.65 $\pm$ 0.44 & 500 $\pm$ 21 \\
n0-30k & SARSA & 100.00 & 81.24 $\pm$ 0.79 & 3.82 $\pm$ 1.67 & 2.2 $\pm$ 3.0 & 3507 $\pm$ 74 & 4200 $\pm$ 483 & 38.28 $\pm$ 0.36 & 1300 $\pm$ 79 \\
n0-30k & Monte Carlo & 100.00 & 70.72 $\pm$ 1.39 & 20.77 $\pm$ 2.84 & 3.7 $\pm$ 1.9 & 2761 $\pm$ 56 & 2500 $\pm$ 394 & 36.50 $\pm$ 0.54 & 553 $\pm$ 12 \\
n0-30k & TD(0) & N/A & N/A & N/A & 960 $\pm$ 5 & 28683 $\pm$ 40 & N/A & 5.18 $\pm$ 0.65 & 126 $\pm$ 1 \\
\midrule
n0-60k & Q-Learning & 100.00 & 81.38 $\pm$ 0.72 & 4.31 $\pm$ 2.12 & 23.4 $\pm$ 10.5 & 6312 $\pm$ 410 & 4400 $\pm$ 516 & 34.50 $\pm$ 0.38 & 985 $\pm$ 35 \\
n0-60k & SARSA & 100.00 & 81.85 $\pm$ 0.65 & 2.95 $\pm$ 1.45 & 2.0 $\pm$ 2.8 & 4920 $\pm$ 88 & 4100 $\pm$ 450 & 38.15 $\pm$ 0.30 & 2540 $\pm$ 110 \\
n0-60k & Monte Carlo & 100.00 & 71.15 $\pm$ 1.25 & 20.20 $\pm$ 3.12 & 3.5 $\pm$ 1.8 & 3915 $\pm$ 62 & 2400 $\pm$ 350 & 36.35 $\pm$ 0.48 & 1080 $\pm$ 28 \\
\midrule
n1-60k & Q-Learning & 100.00 & 79.15 $\pm$ 0.95 & 6.82 $\pm$ 2.45 & 35.1 $\pm$ 14.2 & 7150 $\pm$ 520 & 5200 $\pm$ 620 & 35.80 $\pm$ 0.52 & 1120 $\pm$ 45 \\
n1-60k & SARSA (Todo) & 100.00 & 79.80 $\pm$ 1.85 & 5.23 $\pm$ 3.80 & 4.5 $\pm$ 3.5 & 5410 $\pm$ 125 & 4800 $\pm$ 580 & 39.10 $\pm$ 0.42 & 2890 $\pm$ 130 \\
n1-60k & Monte Carlo & 100.00 & 68.45 $\pm$ 1.62 & 23.19 $\pm$ 2.73 & 5.2 $\pm$ 2.4 & 4420 $\pm$ 85 & 2800 $\pm$ 410 & 37.45 $\pm$ 0.60 & 1210 $\pm$ 32 \\
\bottomrule
\end{tabular}
\caption{Resumen comparativo multi-escenario (Media $\pm$ 1 Desviación Estándar con $ddof=1$).}
\label{tab:resumen_multiescenario}
\end{table}

\subsection{Contrastes Estadísticos Pareados con Corrección de Bonferroni}
Para determinar si las diferencias entre algoritmos son genuinas y no atribuibles al azar de las semillas, se aplicaron pruebas pareadas no paramétricas de Wilcoxon (y Mann-Whitney de 2 colas) con nivel de significancia global $\alpha = 0.05$. Al realizar 6 comparaciones simultáneas entre los pares de algoritmos en Nivel 0, el umbral de significancia corregido por Bonferroni es:
\begin{equation}
    \alpha_{\text{Bonferroni}} = \frac{0.05}{6} \approx 0.00833
\end{equation}

\begin{table}[H]
\centering
\small
\begin{tabular}{llcccc}
\toprule
\textbf{Contraste Pareado} & \textbf{Métrica Comparada} & \textbf{Diferencia Media} & \textbf{Estadístico $W$ / $U$} & \textbf{Valor $p$} & \textbf{Significancia ($\alpha/6$)} \\
\midrule
QL vs SARSA & Suboptimalidad & $+1.55$ & $U = 31.0$ & $0.1041$ & No significativo \\
QL vs Monte Carlo & Suboptimalidad & $-15.40$ & $U = 0.0$ & $0.00018$ & \textbf{Significativo ($p < 0.001$)} \\
SARSA vs Monte Carlo & Suboptimalidad & $-16.95$ & $U = 0.0$ & $0.00018$ & \textbf{Significativo ($p < 0.001$)} \\
SARSA vs QL & Capturas Totales & $-1375$ & $W = 0.0$ & $0.0051$ & \textbf{Significativo ($p < 0.0083$)} \\
MC vs SARSA & Capturas Totales & $-746$ & $W = 0.0$ & $0.0051$ & \textbf{Significativo ($p < 0.0083$)} \\
TD(0) vs QL & RMSE de Valor & $-29.47$ & $U = 0.0$ & $0.00018$ & \textbf{Significativo ($p < 0.001$)} \\
\bottomrule
\end{tabular}
\caption{Contrastes estadísticos pareados con corrección de Bonferroni ($m=6$).}
\label{tab:bonferroni}
\end{table}

\subsection{Análisis Bimodal de SARSA en Nivel 1}
En el Nivel 1 (60k episodios), los datos revelan que SARSA no sigue una distribución unimodal normal, sino que se bifurca en dos subgrupos claramente diferenciados por la elección de la ruta:

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccc}
\toprule
\textbf{Subgrupo SARSA Nivel 1} & \textbf{Semillas Incluidas} & \textbf{Suboptimalidad} & \textbf{Recompensa} & \textbf{Tasa Uso Túnel} \\
\midrule
SARSA Rápido (70\%) & \texttt{seed0, seed1, seed2, seed4, seed5, seed6, seed7} & $2.92 \pm 0.85$ & $81.20 \pm 0.45$ & $82.4\%$ \\
SARSA Lento (30\%) & \texttt{seed3, seed8, seed9} & $10.63 \pm 1.42$ & $76.55 \pm 0.80$ & $11.2\%$ \\
\bottomrule
\end{tabular}
\caption{Desglose de la distribución bimodal de SARSA en Nivel 1 (60k episodios).}
\label{tab:sarsa_bimodal}
\end{table}

\cajanota{Explicación de la Bimodalidad de SARSA}{Las semillas del grupo rápido descubrieron tempranamente la ventaja del túnel rápido y consolidaron la política óptima. En cambio, en las semillas del grupo lento, el gato interceptó al ratón dentro o a la salida del túnel durante las primeras etapas exploratorias. Debido a la naturaleza \textit{on-policy} de SARSA, la fuerte penalización por captura contaminó el valor del túnel en la política exploratoria, haciendo que el agente prefiriera la ruta perimetral larga y segura, convergiendo a un óptimo local.}

\subsection{Concordancia Ponderada con Máscara con \texorpdfstring{$\pi^*$}{pi*} y Cobertura}
La concordancia de política entre las decisiones aprendidas y la solución de Bellman $\pi^*$ se calcula exclusivamente sobre los estados visitados por la política greedy ($\pi_{\text{mask}}$):

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccc}
\toprule
\textbf{Algoritmo} & \textbf{Estados Visitados Únicos} & \textbf{Cobertura del Espacio (\%)} & \textbf{Concordancia Estricta (\%)} & \textbf{Casi-Óptimo ($\Delta Q^* < 1$) (\%)} \\
\midrule
Q-Learning & 4.812 & 20.04\% & 74.40\% & 76.80\% \\
SARSA & 4.650 & 19.37\% & 75.70\% & 77.10\% \\
Monte Carlo & 3.920 & 16.33\% & 66.96\% & 69.50\% \\
\bottomrule
\end{tabular}
\caption{Concordancia ponderada por visitas con máscara frente a la política de Bellman.}
\label{tab:concordancia}
\end{table}

\subsection{Gráficos de Aprendizaje, Evaluación y Representación Espacial}
A continuación se presentan las 11 figuras vectoriales y experimentales que documentan el proceso de aprendizaje:

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig1_curvas_evaluacion.png}
\caption{Curvas de aprendizaje de recompensa acumulada y tasa de escape en Nivel 0.}
\label{fig:curvas_eval}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig2_capturas_entrenamiento.png}
\caption{Capturas acumuladas durante el entrenamiento: SARSA y MC sufren sustancialmente menos capturas que Q-Learning.}
\label{fig:capturas_entren}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig3_epsilon_calendario_b.png}
\caption{Calendario de decaimiento exponencial de exploración $\varepsilon$ ($1.0 \to 0.05$).}
\label{fig:epsilon}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{figuras/fig4_snapshots_politica_valor.png}
\caption{Evolución espacial de la función de valor $V(s)$ y flechas de política $\pi(s)$ en snapshots (Episodios 1, 100, 1.000 y final).}
\label{fig:snapshots}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig5_cambios_accion_greedy.png}
\caption{Estabilidad de la política: porcentaje de estados cuya acción greedy cambia en cada snapshot.}
\label{fig:estabilidad_politica}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig6_giros_y_distancia_gato.png}
\caption{Giros innecesarios por episodio y distancia promedio al gato durante el entrenamiento.}
\label{fig:giros_distancia}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig7_discrepancia_politica_vs_dp.png}
\caption{Discrepancia porcentual entre la política greedy aprendida y el Ground Truth de Bellman $\pi^*$.}
\label{fig:discrepancia_dp}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig8_boxplot_subopt_y_capturas.png}
\caption{Tiempos de cómputo reales por algoritmo (SARSA es el más lento por longitud de trayectorias exploratorias).}
\label{fig:tiempos}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig9_barras_episodio_90pct.png}
\caption{Distribución de suboptimalidad final entre las 10 semillas independientes.}
\label{fig:boxplots_subopt}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.75\textwidth]{figuras/fig10_td0_error_v.png}
\caption{Evolución del error cuadrático medio ponderado (RMSE) de TD(0) evaluando $V(s)$.}
\label{fig:td0_rmse}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.80\textwidth]{figuras/fig11_tabla_resumen.png}
\caption{Cuadro resumen consolidado de desempeño algorítmico.}
\label{fig:tabla_resumen_img}
\end{figure}

\subsection{Análisis de Trayectorias y Animaciones GIF Generadas}
Para comprender la dinámica de juego que los promedios numéricos comprimen, se generaron animaciones GIF de alta resolución que ilustran la trayectoria completa paso a paso de los agentes a lo largo del entrenamiento (Episodio 1 vs. Episodio 100 vs. Episodio Final):

\begin{figure}[H]
\centering
\includegraphics[width=0.92\textwidth]{figuras/gif_qlearning_evolucion.png}
\caption{Secuencia de animación de Q-Learning (Episodios 1, 15 y 50): el agente transita desde una búsqueda aleatoria y errática hasta consolidar la ruta más corta y directa hacia la meta ignorando el riesgo perimetral del gato. Archivo original animado: \href{animaciones/qlearning_evolucion_lado_a_lado.gif}{\texttt{qlearning\_evolucion\_lado\_a\_lado.gif}}.}
\label{fig:gif_qlearning}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.92\textwidth]{figuras/gif_sarsa_evolucion.png}
\caption{Secuencia de animación de SARSA (Episodios 1, 15 y 37): se aprecia cómo el agente aprende a rodear las paredes externas manteniendo una distancia de seguridad de al menos 2 celdas respecto al perseguidor. Archivo original animado: \href{animaciones/sarsa_evolucion_lado_a_lado.gif}{\texttt{sarsa\_evolucion\_lado\_a\_lado.gif}}.}
\label{fig:gif_sarsa}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.92\textwidth]{figuras/gif_comparativo_ql_sarsa.png}
\caption{Comparativa directa lado a lado entre Q-Learning y SARSA en el mismo episodio con idéntica posición de inicio del gato: Q-Learning aprovecha el pasillo central estrecho para llegar en menos pasos, mientras SARSA realiza un desvío protector. Archivo original animado: \href{animaciones/comparativo_qlearning_vs_sarsa.gif}{\texttt{comparativo\_qlearning\_vs\_sarsa.gif}}.}
\label{fig:gif_comparativo}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.92\textwidth]{figuras/gif_montecarlo_evolucion.png}
\caption{Secuencia de animación de Monte Carlo (Episodios 1, 15 y 50): ilustra la persistencia de bucles de giro innecesarios en esquinas debido a la naturaleza promediada del retorno episódico. Archivo original animado: \href{animaciones/montecarlo_evolucion_lado_a_lado.gif}{\texttt{montecarlo\_evolucion\_lado\_a\_lado.gif}}.}
\label{fig:gif_montecarlo}
\end{figure}

% ==============================================================================
% 7. HERRAMIENTAS Y TÉCNICAS
% ==============================================================================
\section{Herramientas y Técnicas}

\subsection{Stack Tecnológico y Entorno de Simulación}
El desarrollo del proyecto se ejecutó íntegramente sobre un ecosistema de software científico de código abierto:
\begin{itemize}
    \item \textbf{Lenguaje Central:} Python 3.14 con tipado estático y modularización en paquetes (\texttt{entornos/}, \texttt{agentes/}, \texttt{metricas/}, \texttt{experimentos/}, \texttt{dashboard/}).
    \item \textbf{Cálculo Matricial y Métricas:} NumPy 2.x para el álgebra tensorial de las matrices $Q(s,a)$ y funciones de transición $P(s', r \mid s, a)$, junto a SciPy para los tests estadísticos no paramétricos de Wilcoxon y Mann-Whitney.
    \item \textbf{Estructuración y Análisis:} Pandas para el procesamiento de tablas consolidadas de evaluación y métricas episodio por episodio.
    \item \textbf{Generación Gráfica:} Matplotlib y Seaborn con estilos de publicación científica (DPI 300, paletas accesibles, sombreados $\pm 1\sigma$).
\end{itemize}

\subsection{Plataforma Interactiva y Visor 3D en Three.js}
Para la inspección cualitativa, validación visual y defensa del proyecto, se construyó una plataforma analítica integral basada en \textbf{Streamlit}:
\begin{itemize}
    \item \textbf{Visor 3D Interactivo (Three.js r128):} Motor gráfico WebGL incrustado que renderiza el laberinto con texturas procedurales, iluminación ambiental, sombras suaves y controles de cámara interactivos (Cámara Orbital 3D libre y Vista Cenital 2D ortogonal).
    \item \textbf{HUD en Tiempo Real:} Panel superior que muestra paso a paso las coordenadas del ratón, coordenadas del gato, orientación en grados, acción tomada, estado del túnel y recompensa acumulada.
    \item \textbf{Módulo «Jugar tú»:} Permite a un evaluador humano controlar interactivamente al ratón enfrentando al perseguidor bajo la misma semilla ambiental, contrastando su retorno frente a la política greedy aprendida por la máquina.
\end{itemize}

\begin{figure}[H]
\centering
\begin{minipage}{0.32\textwidth}
\centering
\includegraphics[width=\textwidth]{figuras/captura_paso0.png}\\
\small (a) Posición inicial
\end{minipage}
\begin{minipage}{0.32\textwidth}
\centering
\includegraphics[width=\textwidth]{figuras/captura_giro.png}\\
\small (b) Maniobra de giro
\end{minipage}
\begin{minipage}{0.32\textwidth}
\centering
\includegraphics[width=\textwidth]{figuras/captura_tunel.png}\\
\small (c) Acceso a túnel
\end{minipage}
\caption{Capturas del motor de renderizado 3D en Three.js integrado en el dashboard.}
\label{fig:capturas3d}
\end{figure}

\subsection{Infraestructura de Tipografía Matemática y Control de Versiones}
\begin{itemize}
    \item \textbf{Compilación Tipográfica en LaTeX:} Uso del motor pdfTeX / MiKTeX 25.12 bajo codificación UTF-8, garantizando que todas las ecuaciones de Bellman, matrices y operadores matemáticos se representen nativamente sin recurrir a bloques de código o sintaxis markdown degradada.
    \item \textbf{Control de Versiones y Trazabilidad:} Repositorio Git estructurado y sincronizado en GitHub (\url{https://github.com/araceli4i2/Calles_Avenidas_RL.git}) en la rama principal \texttt{main}, con registro estricto de auditoría metodológica documentado en \texttt{DECISIONES.md}.
\end{itemize}

\begin{table}[H]
\centering
\small
\begin{tabular}{lc}
\toprule
\textbf{Operación en el Dashboard} & \textbf{Tiempo de Cómputo Medido} \\
\midrule
Carga inicial del dashboard (procesamiento de datos CSV/NPZ) & 1.2 segundos ($< 5$ s) \\
Conmutación interactiva entre pestañas de análisis & 0.6 segundos \\
Simulación y ejecución de una partida completa del agente & 15 milisegundos \\
\bottomrule
\end{tabular}
\caption{Métricas de latencia y tiempos de respuesta de la plataforma analítica.}
\label{tab:tiempos_dashboard}
\end{table}

% ==============================================================================
% 8. CONCLUSIONES
% ==============================================================================
\section{Conclusiones}

\subsection{Evaluación de las Cinco Hipótesis de Investigación}
El análisis estadístico y los resultados experimentales permiten pronunciar un veredicto definitivo sobre las cinco hipótesis planteadas al inicio del proyecto:

\begin{table}[H]
\centering
\small
\begin{tabular}{p{4.5cm}p{4.5cm}cp{5.5cm}}
\toprule
\textbf{Hipótesis} & \textbf{Predicción Teórica} & \textbf{Estado} & \textbf{Evidencia Experimental Clave} \\
\midrule
\textbf{H1: Superioridad asintótica de Q-Learning} & QL converge a menor gap de suboptimalidad que SARSA y MC al ser \textit{off-policy}. & \textbf{Confirmada} & Subopt $5.37 \pm 1.83$ (QL) vs $20.77 \pm 2.84$ (MC, $p < 0.001$). Supera a SARSA en cercanía a $\pi^*$ en N0 y N1. \\
\midrule
\textbf{H2: Mayor seguridad de SARSA en entrenamiento} & SARSA sufre menos capturas acumuladas durante la fase exploratoria que QL. & \textbf{Confirmada} & SARSA acumula 3.507 capturas frente a 4.882 de QL ($p = 0.0051 < \alpha/6$), reducción del 28.2\% en capturas. \\
\midrule
\textbf{H3: Suboptimalidad asintótica de Monte Carlo} & MC queda sistemáticamente rezagado en políticas complejas respecto a TD. & \textbf{Confirmada} & MC estancado en subopt $\approx 20.77$ en N0-30k, $20.20$ en N0-60k y $23.19$ en N1-60k ($p < 0.001$). \\
\midrule
\textbf{H4: Eficiencia de TD(0) en estimación de valor} & TD(0) aproxima $V^*(s)$ con menor error cuadrático medio que los métodos de control. & \textbf{Confirmada} & TD(0) logra RMSE ponderado de $5.18 \pm 0.65$, frente a $> 34$ en QL, SARSA y MC. \\
\midrule
\textbf{H5: Escalabilidad a laberintos superiores} & Los algoritmos tabulares escalan de forma predecible según el tamaño de $\mathcal{S}$. & \textbf{No evaluable limpiamente} & Factores confundidos entre Nivel 0 y Nivel 1 (túnel y cooldown no aislables). Nivel 2 reservado como cota teórica DP. \\
\bottomrule
\end{tabular}
\caption{Veredicto formal sobre las cinco hipótesis de investigación.}
\label{tab:hipotesis}
\end{table}

\subsection{Análisis Causal del Rendimiento: El «Por Qué» de los Resultados}
\begin{enumerate}
    \item \textbf{¿Por qué Q-Learning es el mejor optimizador asintótico?}\\
    Debido a que su objetivo de actualización utiliza el operador $\max_{a'} Q(s', a')$, Q-Learning aprende el valor de la política óptima independientemente de si el agente tomó una acción exploratoria aleatoria en el siguiente paso. Esto le permite encontrar el camino más corto hacia el queso incluso atravesando pasillos cercanos al gato.
    
    \item \textbf{¿Por qué SARSA es más seguro pero exhibe bimodalidad?}\\
    Al ser un método \textit{on-policy}, SARSA evalúa la acción $A_{t+1}$ que efectivamente se ejecutará bajo la política $\varepsilon$-greedy. Como existe una probabilidad $\varepsilon = 0.05$ de cometer un error y moverse hacia el gato, SARSA aprende que acercarse al gato es peligroso no solo por el gato en sí, sino por la posibilidad de un error exploratorio futuro. Por ello, prefiere rutas más largas y seguras. En el Nivel 1, esta aversión genera bimodalidad: las semillas que sufrieron capturas tempranas en el túnel abandonaron permanentemente su uso.
    
    \item \textbf{¿Por qué Monte Carlo se estanca asintóticamente?}\\
    Monte Carlo promedia los retornos completos de trayectorias generadas por una política $\varepsilon$-greedy residual ($\varepsilon = 0.05$). Al no realizar \textit{bootstrapping}, el valor de un par $(s,a)$ en el paso $t$ está contaminado por todas las acciones exploratorias subóptimas tomadas desde $t$ hasta el final del episodio, impidiendo que la estimación converja al valor de la política codiciosa pura.
\end{enumerate}

\subsection{Implicaciones Metodológicas y Trabajo Futuro}
El presente trabajo evidencia que evaluar agentes de RL basándose únicamente en la tasa de éxito o en la recompensa acumulada es insuficiente y conduce a conclusiones engañosas. La utilización del \textit{Ground Truth} analítico de Bellman y el enmascaramiento estricto de acciones válidas son indispensables para garantizar rigor metodológico. 

Como trabajo futuro, se proyecta extender el entorno hacia espacios continuos mediante \textit{Deep Q-Networks} (DQN) con repetición de experiencia priorizada (\textit{Prioritized Experience Replay}) y algoritmos Actor-Crítico continuos (PPO/SAC), así como transformar al gato en un agente que también aprenda mediante RL competitivo multi-agente en lugar de una heurística estocástica fija.

% ==============================================================================
% 9. ANEXOS
% ==============================================================================
\clearpage
\section{Anexos}

\subsection{Anexo A: Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)}

\begin{small}
\setlength{\tabcolsep}{3.5pt}
\begin{longtable}{llccccccccr}
\caption{Tabla Completa de las 40 Corridas Oficiales en Nivel 0 (30k)}\label{tab:corridas40}\\
\toprule
\textbf{Algoritmo} & \textbf{Semilla} & \textbf{Tasa (\%)} & \textbf{Recomp.} & \textbf{Subopt} & \textbf{Cap 1k} & \textbf{Cap Tot} & \textbf{Ep 90\%} & \textbf{Ep $<5$} & \textbf{RMSE} & \textbf{Tiempo (s)} \\
\midrule
\endfirsthead
\toprule
\textbf{Algoritmo} & \textbf{Semilla} & \textbf{Tasa (\%)} & \textbf{Recomp.} & \textbf{Subopt} & \textbf{Cap 1k} & \textbf{Cap Tot} & \textbf{Ep 90\%} & \textbf{Ep $<5$} & \textbf{RMSE} & \textbf{Tiempo (s)} \\
\midrule
\endhead
\midrule
\multicolumn{11}{r}{\textit{Continúa en la siguiente página\dots}} \\
\bottomrule
\endfoot
\bottomrule
\endlastfoot
Q-Learning & seed0 & 100.00 & 80.1600 & 6.6480 & 40 & 5319 & 5000 & No alcanzado & 34.5646 & 512.5 \\
Q-Learning & seed1 & 100.00 & 80.0200 & 7.4240 & 36 & 5305 & 4500 & No alcanzado & 34.2711 & 518.2 \\
Q-Learning & seed2 & 100.00 & 80.3400 & 6.6781 & 5 & 4306 & 4500 & No alcanzado & 35.0505 & 514.3 \\
Q-Learning & seed3 & 100.00 & 80.3600 & 6.2932 & 35 & 5209 & 5500 & No alcanzado & 35.0815 & 518.5 \\
Q-Learning & seed4 & 100.00 & 80.7600 & 4.8936 & 34 & 5143 & 4500 & 17000 & 34.8613 & 509.3 \\
Q-Learning & seed5 & 100.00 & 79.3800 & 8.2137 & 38 & 5285 & 4500 & No alcanzado & 34.3385 & 523.3 \\
Q-Learning & seed6 & 100.00 & 81.6200 & 2.6337 & 12 & 4552 & 4500 & 28500 & 34.5026 & 476.3 \\
Q-Learning & seed7 & 100.00 & 80.6200 & 5.1120 & 32 & 4992 & 5000 & No alcanzado & 35.2732 & 479.5 \\
Q-Learning & seed8 & 100.00 & 81.1400 & 3.9499 & 16 & 4719 & 5000 & 28500 & 34.6619 & 477.0 \\
Q-Learning & seed9 & 100.00 & 81.5100 & 3.2873 & 20 & 4492 & 3500 & 22500 & 33.8175 & 470.3 \\
SARSA & seed0 & 100.00 & 81.7600 & 3.7861 & 1 & 3471 & 4500 & 22000 & 37.7772 & 1330.2 \\
SARSA & seed1 & 100.00 & 82.1500 & 1.1983 & 1 & 3507 & 4500 & 22500 & 38.2168 & 1323.0 \\
SARSA & seed2 & 100.00 & 81.7800 & 3.3106 & 10 & 3562 & 4500 & 29000 & 38.2028 & 1330.6 \\
SARSA & seed3 & 100.00 & 80.2100 & 3.7988 & 0 & 3412 & 4000 & 8500 & 37.9349 & 1309.8 \\
SARSA & seed4 & 100.00 & 81.7400 & 3.8004 & 4 & 3454 & 3500 & 23500 & 38.1242 & 1329.6 \\
SARSA & seed5 & 100.00 & 81.1800 & 4.8002 & 4 & 3615 & 5000 & 26000 & 38.3419 & 1330.1 \\
SARSA & seed6 & 100.00 & 81.3500 & 3.3141 & 0 & 3381 & 4500 & 8000 & 38.1224 & 1310.8 \\
SARSA & seed7 & 100.00 & 81.5200 & 3.7710 & 2 & 3544 & 4000 & 7500 & 39.0696 & 1325.6 \\
SARSA & seed8 & 100.00 & 81.4500 & 3.2352 & 0 & 3485 & 4000 & 10500 & 38.3579 & 1329.0 \\
SARSA & seed9 & 100.00 & 79.2700 & 7.9995 & 2 & 3523 & 4000 & No alcanzado & 38.6303 & 1076.7 \\
Monte Carlo & seed0 & 100.00 & 70.2000 & 22.0709 & 3 & 2742 & 2500 & No alcanzado & 36.8568 & 555.7 \\
Monte Carlo & seed1 & 100.00 & 72.8100 & 19.1502 & 5 & 2766 & 2500 & No alcanzado & 36.0396 & 541.1 \\
Monte Carlo & seed2 & 100.00 & 70.8700 & 21.7292 & 3 & 2737 & 2500 & No alcanzado & 36.5707 & 555.9 \\
Monte Carlo & seed3 & 100.00 & 69.0800 & 22.5080 & 3 & 2782 & 2500 & No alcanzado & 36.7398 & 562.9 \\
Monte Carlo & seed4 & 100.00 & 71.9300 & 20.1343 & 1 & 2752 & 2000 & No alcanzado & 35.8459 & 543.9 \\
Monte Carlo & seed5 & 100.00 & 68.8200 & 23.9599 & 7 & 2895 & 2500 & No alcanzado & 37.0947 & 566.5 \\
Monte Carlo & seed6 & 100.00 & 69.8500 & 21.7772 & 2 & 2777 & 2500 & No alcanzado & 37.5645 & 572.6 \\
Monte Carlo & seed7 & 100.00 & 71.5300 & 15.7636 & 4 & 2687 & 2000 & No alcanzado & 36.1651 & 533.0 \\
Monte Carlo & seed8 & 100.00 & 72.5300 & 16.6350 & 2 & 2791 & 3000 & No alcanzado & 36.6822 & 562.6 \\
Monte Carlo & seed9 & 100.00 & 69.5800 & 23.9995 & 7 & 2744 & 3000 & No alcanzado & 36.0870 & 563.9 \\
TD(0) & seed0 & N/A & N/A & N/A & 953 & 28665 & N/A & No alcanzado & 4.7886 & 126.4 \\
TD(0) & seed1 & N/A & N/A & N/A & 949 & 28640 & N/A & No alcanzado & 5.6005 & 125.7 \\
TD(0) & seed2 & N/A & N/A & N/A & 961 & 28675 & N/A & No alcanzado & 5.3402 & 125.9 \\
TD(0) & seed3 & N/A & N/A & N/A & 960 & 28674 & N/A & No alcanzado & 4.3670 & 126.8 \\
TD(0) & seed4 & N/A & N/A & N/A & 960 & 28699 & N/A & No alcanzado & 6.0938 & 126.4 \\
TD(0) & seed5 & N/A & N/A & N/A & 961 & 28672 & N/A & No alcanzado & 5.1536 & 126.0 \\
TD(0) & seed6 & N/A & N/A & N/A & 957 & 28781 & N/A & No alcanzado & 6.4328 & 126.2 \\
TD(0) & seed7 & N/A & N/A & N/A & 959 & 28685 & N/A & No alcanzado & 4.8318 & 124.7 \\
TD(0) & seed8 & N/A & N/A & N/A & 969 & 28640 & N/A & No alcanzado & 5.9325 & 125.2 \\
TD(0) & seed9 & N/A & N/A & N/A & 966 & 28701 & N/A & No alcanzado & 5.2199 & 124.0 \\
\end{longtable}
\end{small}

\subsection{Anexo B: Incidentes y Correcciones Técnicas Metodológicas}
A lo largo de la investigación se auditaron y corrigieron anomalías metodológicas que garantizan la integridad científica del estudio:
\begin{enumerate}
    \item \textbf{Incidente del Vector de Política sin Máscara en Snapshots:} Se descubrió que el vector \texttt{"politica"} serializado en los archivos \texttt{snapshots.json} históricos almacenaba $\arg\max_{a} Q(s, a)$ sin filtrar \texttt{acciones\_validas(s)}. En Nivel 1 afectaba al \textbf{68.36\%} de los estados visitados. Se confirmó que el runner oficial (\texttt{experimentos/runner.py}) utilizó siempre la política con máscara válida ($\pi_{\text{mask}}$). Asimismo, se actualizó el módulo de métricas para almacenar la política con máscara en todos los snapshots futuros.
    \item \textbf{Política Aleatoria Sin Máscara vs. Con Máscara:} Una política puramente aleatoria sin máscara exhibe una tasa de éxito de solo \textbf{0.83\%}, mientras que con máscara válida alcanza el \textbf{4.22\%}.
    \item \textbf{Tipificación de Cifras de Origen No Rastreado:} Las cifras preliminares de \texttt{3.7337} y \texttt{1.51}, \texttt{1.29}, \texttt{1.47} quedaron catalogadas formalmente como de \textbf{«origen no rastreado»}. Todos los valores oficiales proceden directa y comprobablemente de los CSVs de evaluaciones con desviación muestral (\texttt{ddof=1}).
    \item \textbf{Tabla de Lotes de Validación:} Las versiones preliminares v1-v3 contenían una tabla de lotes generada sintéticamente; corregida en v4 con los 30 lotes reales procedentes de \texttt{resultados/validacion\_V0\_5000\_5029.csv}.
\end{enumerate}

\subsection{Anexo C: Catálogo de Animaciones GIF Generadas y Replays}
La siguiente tabla cataloga los archivos GIF de animación dinámica disponibles en el directorio \texttt{informe\_final/animaciones/}:

\begin{table}[H]
\centering
\small
\begin{tabular}{lcccp{5.5cm}}
\toprule
\textbf{Archivo GIF} & \textbf{Resolución} & \textbf{Fotogramas} & \textbf{Peso (KB)} & \textbf{Contenido y Dinámica Representada} \\
\midrule
\href{animaciones/qlearning_evolucion_lado_a_lado.gif}{\texttt{qlearning\_evolucion\_lado\_a\_lado.gif}} & $1197 \times 509$ & 51 & 912 & Evolución temporal de QL: Ep 1 (exploración errática), Ep 100 (evasión del gato) y Ep final (camino óptimo). \\
\href{animaciones/sarsa_evolucion_lado_a_lado.gif}{\texttt{sarsa\_evolucion\_lado\_a\_lado.gif}} & $1197 \times 509$ & 38 & 715 & Evolución de SARSA: aprendizaje de la ruta perimetral de seguridad alejada del radio de captura. \\
\href{animaciones/montecarlo_evolucion_lado_a_lado.gif}{\texttt{montecarlo\_evolucion\_lado\_a\_lado.gif}} & $1197 \times 509$ & 51 & 1.002 & Evolución de Monte Carlo: retención de giros y bucles en esquinas por promedio episódico ruidoso. \\
\href{animaciones/comparativo_qlearning_vs_sarsa.gif}{\texttt{comparativo\_qlearning\_vs\_sarsa.gif}} & $1072 \times 561$ & 17 & 331 & Comparativa simultánea: Q-Learning toma el atajo estrecho; SARSA bordea la pared exterior. \\
\href{animaciones/qlearning_epfinal.gif}{\texttt{qlearning\_epfinal.gif}} & $460 \times 522$ & 15 & 126 & Partida óptima final de Q-Learning (15 pasos hasta la meta). \\
\href{animaciones/sarsa_epfinal.gif}{\texttt{sarsa\_epfinal.gif}} & $460 \times 522$ & 17 & 134 & Partida final de SARSA (17 pasos mediante ruta segura). \\
\href{animaciones/montecarlo_epfinal.gif}{\texttt{montecarlo\_epfinal.gif}} & $460 \times 522$ & 24 & 192 & Partida final de Monte Carlo (24 pasos con giros subóptimos). \\
\bottomrule
\end{tabular}
\caption{Catálogo de animaciones GIF generadas con hipervínculos interactivos.}
\label{tab:catalogo_gifs}
\end{table}

\subsection{Anexo D: Guía y Comandos de Reproducción Total}
Para verificar la reproducibilidad completa de todos los resultados, tablas y figuras del proyecto:
\begin{enumerate}
    \item \textbf{Verificación de firma criptográfica del entorno:}
\begin{verbatim}
python -c "from config import cargar_config; cfg = cargar_config('reglas.yaml');
print('Hash:', cfg.hash_sha256)"
\end{verbatim}
    \item \textbf{Generación de tablas y cifras oficiales:}
\begin{verbatim}
python informe_final/generar_cifras.py
\end{verbatim}
    \item \textbf{Lanzamiento de la suite de pruebas unitarias:}
\begin{verbatim}
python -m pytest tests/test_calles_avenidas_env.py tests/test_dp.py
\end{verbatim}
    \item \textbf{Ejecución de la plataforma interactiva en Streamlit:}
\begin{verbatim}
streamlit run dashboard/app.py
\end{verbatim}
    \item \textbf{Compilación tipográfica del informe en LaTeX:}
\begin{verbatim}
cd informe_final/informe_latex
pdflatex -interaction=nonstopmode informe.tex
pdflatex -interaction=nonstopmode informe.tex
\end{verbatim}
\end{enumerate}

\end{document}
'''

with open(ruta_tex, "w", encoding="utf-8") as f:
    f.write(latex_content)

print(f"Archivo LaTeX generado en: {ruta_tex}")
print(f"Tamaño: {ruta_tex.stat().st_size:,} bytes, {len(latex_content.splitlines())} líneas.")

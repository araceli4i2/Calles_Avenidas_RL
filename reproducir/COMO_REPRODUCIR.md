# Guía de Reproducción Completa del Proyecto

Este documento describe paso a paso cómo reproducir desde cero todos los resultados, tablas, figuras, animaciones y el informe final del proyecto **"Calles y Avenidas: Benchmark Tabular de Aprendizaje por Refuerzo"**.

---

## 1. Requisitos del Entorno y Dependencias

- **Sistema Operativo:** Compatible con Windows, Linux y macOS.
- **Python:** Versión $\ge 3.10$ (probado en Python 3.11/3.12).
- **Librerías Python necesarias:**
  ```bash
  pip install numpy scipy matplotlib pyyaml pandas
  ```
- **Herramientas de compilación de documentos (opcional para PDF/DOCX):**
  - [Pandoc](https://pandoc.org/) $\ge 3.0$
  - Motor LaTeX para Pandoc: `xelatex` (distribución MiKTeX o TeXLive).

---

## 2. Configuración y Congelación de Reglas

El archivo canónico de parámetros del entorno se encuentra congelado en:
```
reproducir/reglas_congeladas.yaml
```
Para verificar la integridad criptográfica del archivo de configuración antes de cualquier ejecución:
```python
import hashlib, yaml
with open("reproducir/reglas_congeladas.yaml", "rb") as f:
    h = hashlib.sha256(f.read()).hexdigest()
print("Hash SHA256:", h)
assert h.startswith("3585d247"), "Error: El hash no coincide con la versión canónica oficial."
```
El hash SHA256 canónico oficial es:
`3585d2479f61b0728c31448b1aa103b44b82bc076e033f23ffbe22146e4b9542`.

---

## 3. Flujo de Reproducción Paso a Paso

### Paso 1: Solución Exacta por Programación Dinámica (DP)
Calcula el valor óptimo $V^*(s)$, $Q^*(s, a)$ y la política óptima $\pi^*(s)$ mediante iteración de valor sobre los 24.010 estados:
```bash
python -m agentes.dp
```
*Salida esperada:* Genera `resultados/referencia/dp_referencia.npz` con $V^*(s_0) = 37.976926$.

### Paso 2: Validación Empírica de $V^*(s_0)$ por Simulación Monte Carlo
Ejecuta 300.000 partidas independientes bajo la política óptima $\pi^*$ (30 lotes de 10.000 partidas, semillas 5000 a 5029):
```bash
python scripts/validar_referencia_dp.py
```
*Salida esperada:* Media muestral $\hat{V}(s_0) = 37.977630$, Error estándar $SE = 0.002497$, $z = +0.28$ ($p = 0.7781$), confirmando que $V^*(s_0)$ cae dentro del intervalo de confianza al 95% $[37.972736, 37.982524]$.

### Paso 3: Ejecución del Lote Oficial de 40 Corridas (Fases 1 a 4)
Ejecuta los 4 algoritmos (Q-Learning, SARSA, Monte Carlo On-Policy y TD(0)) sobre 10 semillas independientes cada uno (semillas 0 a 9):
```bash
python scripts/ejecutar_oficiales.py
```
*Tiempos de cómputo oficiales medidos:*
- **Tiempo de pared (*wall-clock*):** 2.873 s ($\approx 47.9$ minutos) en 9 procesos CPU paralelos.
- **Suma de tiempo CPU acumulado:** 24.810 s ($\approx 413.5$ minutos).
- *Nota sobre corridas previas:* La cifra previa de 758 s (12 min 38 s) provino de una corrida preliminar de calibración y benchmarking en un subconjunto de procesos antes del lanzamiento del lote completo oficial de 40 corridas.
*Salida esperada:* Crea las 40 carpetas en `resultados/nivel0/<algoritmo>/seed<0..9>/` con `evaluaciones.csv`, `metricas.csv`, `visitas.npy` y snapshots periódicos.

### Paso 4: Auditoría de Integridad y Sanidad de Datos
Comprueba que las 40 corridas completaron sus 30.000 episodios y que todos los hashes coinciden:
```bash
python verificar_oficiales.py
```
*Salida esperada:* `40/40 corridas verificadas exitosamente con hash SHA256 canónico 3585d247...`.

### Paso 5: Experimento Discriminante Extra con $\varepsilon = 0.01$
Evalúa Q-Learning vs. SARSA bajo exploración residual $\varepsilon = 0.01$ constante (10 semillas x 30.000 episodios):
```bash
python scripts/ejecutar_extra_eps001.py
```
*Salida esperada:* Guarda los resultados en `resultados/extra_eps001/nivel0/`.

### Paso 6: Generación de Figuras Estadísticas y Animaciones
Genera todas las figuras del análisis estadístico y los GIFs cualitativos:
```bash
python metricas/analisis.py
python metricas/animaciones.py
```
*Salida esperada:* Figuras PNG en `informe/figuras/` y animaciones GIF en `informe/animaciones/`.

### Paso 7: Generación Automatizada del Informe Final (Fase 10)
El pipeline del informe garantiza que ninguna cifra se escribe a mano:
```bash
# 1. Calcular estadísticas y generar cifras.json y tablas/*.csv
python informe_final/generar_cifras.py

# 2. Sustituir placeholders en plantilla_informe.md -> informe.md
python informe_final/construir_informe.py

# 3. Auditar estrictamente que ningun decimal escape a cifras.json y verificar claves críticas
python informe_final/verificar_informe.py
```
*Salida esperada:* `verificacion.txt` con 0 bytes y confirmación de que todas las claves críticas ($V^*(s_0)$, hash, estados, suboptimalidades, capturas) coinciden exactamente.

### Paso 8: Compilación a Formatos PDF y DOCX
Para generar los entregables en formato PDF y Microsoft Word desde `informe_final/informe.md`:
```bash
# Compilar a PDF con XeLaTeX
pandoc informe_final/informe.md -o informe_final/informe.pdf --pdf-engine=xelatex --resource-path=informe_final -V geometry:margin=1in

# Compilar a DOCX
pandoc informe_final/informe.md -o informe_final/informe.docx --resource-path=informe_final
```

---

## 4. Estructura de Tags en Git

El repositorio preserva la trazabilidad completa mediante tags anotados inmutables:
- `piloto-v1`: Pruebas de concepto preliminares en 5x5 y 7x7.
- `oficial-v1`: Congelación de hiperparámetros y calendario B.
- `oficial-v2`: Hash estándar canónico y configuración definitiva.
- `oficial-v3`: Commit canónico del código que ejecutó las 40 corridas de nivel0.
- `oficial-v3-analisis`: Análisis de la Fase 6 con contrastes de hipótesis y notebook interactivo.
- `informe-final-v1`: Primera versión del informe final automatizado.
- `informe-final-v2`: Versión definitiva con auditoría estricta de claves críticas, rutas relativas internas y compilación verificada en PDF y DOCX.

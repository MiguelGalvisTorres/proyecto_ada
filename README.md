# Entrega Proyecto Oráculo · Grupo G01

**Universidad Nacional de Colombia · Sede Manizales**
**Facultad de Administración · Administración de Sistemas Informáticos**
**Análisis y Diseño de Algoritmos · 2026-2**

**Integrantes:** Miguel Ángel Galvis Torres · Juan Diego Isaza Ramírez

## Qué es el proyecto

El proyecto busca una configuración de cinco instrucciones (rol, estrategia, formato, estilo y cierre) para que un modelo de lenguaje cumpla reglas estrictas de formato. Cada ranura tiene 8 opciones, así que hay 8^5 = 32 768 configuraciones. Cada evaluación cuesta tiempo de GPU, de modo que el problema es encontrar una buena configuración gastando pocas consultas.

El informe formaliza el problema, demuestra su NP-dureza por reducción desde Cobertura Máxima, deduce la función de eficiencia del algoritmo exacto, T = Θ(k^m · n · ρ), y de las heurísticas, y compara lo medido con lo que predice la teoría.

## Contenido

| Ruta | Qué es |
|---|---|
| informe/informe_proyecto_ada.pdf | Informe final (19 páginas). |
| informe/informe_proyecto_ada.docx | Informe editable. |
| sustentacion/sustentacion.pdf | Presentación de 14 diapositivas. |
| sustentacion/sustentacion.pptx | Presentación editable con notas del orador. |
| entrega.json | Configuración final: G01, semana 9, (1, 6, 1, 4, 7). |
| notebook/proyecto_oraculo_G01.ipynb | Notebook de Colab: búsqueda por coordenadas, validación, entrega y experimento de 5 tamaños. |
| src/exacto.py | Algoritmo exacto: enumeración exhaustiva en un subespacio de k^5 configuraciones. |
| src/coordenadas.py | Búsqueda por coordenadas (algoritmo 3 de la guía). |
| src/bandidos.py | Reparto uniforme, UCB1 (algoritmo 4) y Successive Halving (algoritmo 2). |
| src/cache_oraculo.py | Lectura de la caché del oráculo como matriz de recompensas. |
| experimentos/exp_exacto.py | Corre el exacto en el subespacio (necesita GPU). |
| experimentos/exp_coordenadas.py | Corre la búsqueda por coordenadas (necesita GPU). |
| experimentos/exp_bandidos.py | Uniforme vs UCB1 con B = 100, 200, 400. |
| experimentos/exp_5_tamanos.py | Experimento de 5 tamaños, n = 2, 4, 6, 8, 10: tiempo y precisión de uniforme, UCB1 y Successive Halving. **Corre sin GPU.** |
| datos/cache_oraculo.json | Caché real del oráculo (300 respuestas de Qwen3-1.7B) usada en el experimento de 5 tamaños. |
| resultados/ | CSV de resultados y figura de tiempo contra n. |
| base/ | Archivos del curso sin modificar: oraculo.py, ayudas.py, datos_visibles.json. |

## Algoritmos de la guía

| # | Algoritmo | Estado |
|---|---|---|
| 1 | Backtracking con poda | Analizado teóricamente. El oráculo no expone qué reglas cubre cada opción, así que no se puede calcular una cota de poda útil. |
| 2 | Successive Halving | Implementado. Costo K·n₀·log₂K, independiente de n. |
| 3 | Búsqueda por coordenadas | Implementado. 1 + m(k−1) = 36 evaluaciones por pasada. |
| 4 | Reparto de presupuesto | Implementado: uniforme O(B + K) vs UCB1 O(B·K). |

El algoritmo exacto por enumeración es la referencia exacta que la guía pide por separado.

## Cómo reproducir

### Experimento de 5 tamaños (sin GPU, en cualquier computador)

```bash
pip install matplotlib
python -m experimentos.exp_5_tamanos datos/cache_oraculo.json
```

Debe imprimir `R real: 20 x 10 | unos: 14` y una tabla con n = 2, 4, 6, 8, 10. Guarda `resultados/resultados_5_tamanos.csv` y `resultados/figura_tiempo_vs_n_reproducida.png`. Las precisiones y consultas son deterministas; los tiempos en milisegundos dependen del computador.

### Búsqueda con el modelo (Colab con GPU T4)

1. En Colab: Archivo → Subir notebook → `notebook/proyecto_oraculo_G01.ipynb`.
2. Entorno de ejecución → Cambiar tipo de entorno → T4 GPU.
3. Ejecutar la celda 1, esperar `LISTO` y reiniciar la sesión.
4. Ejecutar las celdas 2 (modelo) y 3 (oráculo con caché en Drive).
5. Celda 4: búsqueda por coordenadas, con tope de 40 configuraciones × 20 instancias y top 3 sobre las 100.
6. Validación con las 87 instancias y entrega (G01, semana 9).

Para usar los módulos de `src/` y `experimentos/` en Colab, sube esta carpeta y agrégala al path:

```python
import sys
sys.path.insert(0, "/content/proyecto_ada")
```

## Resultados principales

- Búsqueda por coordenadas: (1, 6, 1, 4, 7) con 7.0% en las 100 de búsqueda y 6.9% (6/87) en validación.
- Exacto: k = 2 → 32 configuraciones, 64 consultas, 715.5 s; k = 3 → 243 configuraciones, 486 consultas, 4 761.9 s.
- Uniforme vs UCB1: entre 9% y 11%, diferencias dentro del error.
- Successive Halving: 54–76 consultas y tiempo casi constante; UCB1 crece linealmente con n.

## Nota sobre los datos

Se usan los datos reales del repositorio del curso (IF-RLVR): 100 instancias de búsqueda y 87 de validación. La guía menciona instancias sintéticas; el experimento de 5 tamaños varía n sobre una matriz real de respuestas cacheadas.

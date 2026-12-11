# Entrega Proyecto Oráculo · Grupo G01

**Universidad Nacional de Colombia Sede Manizales**
**Facultad de Administración · Administración de Sistemas Informáticos**
**Análisis y Diseño de Algoritmos · 2026-2**

**Integrantes:** Miguel Ángel Galvis Torres · Juan Diego Isaza Ramírez

## Qué es el proyecto

El proyecto busca una configuración de cinco instrucciones (rol, estrategia, formato, estilo y cierre) para que una IA cumpla reglas estrictas. Cada instrucción tiene 8 opciones, así que hay 32 768 configuraciones posibles. Como cada prueba cuesta GPU, no se pueden probar todas: hay que buscar una buena configuración con pocas consultas.

El informe explica la formalización, la dificultad del problema, los algoritmos y los resultados. La presentación resume el trabajo para la sustentación.

## Contenido de la carpeta

| Ruta | Qué es |
|---|---|
| informe/informe_proyecto_ada.pdf | Informe final sencillo, 10 páginas. |
| informe/informe_proyecto_ada.docx | Informe editable. |
| sustentacion/sustentacion.pdf | Presentación de 14 diapositivas. |
| sustentacion/sustentacion.pptx | Presentación editable con notas. |
| entrega.json | Configuración final: G01, semana 9, (1, 6, 1, 4, 7). |
| src/exacto.py | Algoritmo exacto en subespacio. |
| src/coordenadas.py | Búsqueda por coordenadas. |
| src/bandidos.py | Uniforme, UCB1 y Successive Halving. |
| src/cache_oraculo.py | Utilidad para leer la caché. |
| experimentos/ | Envoltorios para ejecutar los experimentos. |
| resultados/ | CSV resumen y figura del experimento de 5 tamaños. |
| base/ | Archivos del curso sin modificar: oraculo.py, ayudas.py, datos_visibles.json. |

## Cómo ejecutar en Colab

1. Abrir el notebook del curso:
   https://colab.research.google.com/github/DanielMelo404/Proyecto-Oraculo-AyD/blob/main/proyecto_oraculo.ipynb
2. Elegir GPU T4 y ejecutar la celda 1 del curso. Esperar LISTO y reiniciar.
3. Subir esta carpeta a Colab, por ejemplo a /content/Entrega_G01.
4. Ejecutar la celda 2 del curso para cargar el modelo.
5. Ejecutar la celda 3 del curso para crear el oráculo y dividir los datos.
6. Agregar la carpeta al path:

~~~python
import sys
sys.path.insert(0, "/content/Entrega_G01")
~~~

7. Ejecutar la búsqueda por coordenadas:

~~~python
from src.coordenadas import buscar_coordenadas

resultado = buscar_coordenadas(
    oraculo,
    busqueda,
    n_screen=20,
    reinicios=2,
    max_pasadas=2,
    max_evaluaciones=40,
)
print(resultado.mejor_config)
print(resultado.mejor_precision)
~~~

8. Para el exacto y los bandidos usar los envoltorios de experimentos/.

## Dependencias

- Python 3.10 o superior (el de Colab).
- GPU T4 para cargar el modelo.
- requirements.txt contiene las librerías de Python.
- open-instruct se clona desde GitHub; la celda 1 del notebook del curso ya lo hace.
- Los archivos base están en base/ y no se modificaron.

## Resultados principales

- Búsqueda por coordenadas: 7.0% en 100 preguntas y 6.9% en 87 de validación.
- Exacto: k=2 0.0% (2 preguntas); k=3 50.0% (1 de 2), con 64 y 486 consultas.
- Bandidos: uniforme vs UCB1 entre 9% y 11%, sin ganador claro.
- Successive Halving: 54–76 consultas; 0.05 ms; 10–12.5% en n=8/10.

Se implementaron 3 de los 4 algoritmos de la guía: Successive Halving (2), búsqueda por coordenadas (3) y reparto de presupuesto (4). El backtracking (1) se analiza teóricamente; el exacto por enumeración es la referencia exacta.

## Nota sobre los datos

El proyecto usa los datos reales del repo del curso: 100 instancias de búsqueda y 87 de validación. La guía menciona instancias sintéticas; si la profesora las exige, hay que hablarlo antes de la entrega.

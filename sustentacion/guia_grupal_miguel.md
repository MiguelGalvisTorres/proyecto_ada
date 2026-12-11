# Grupal · Miguel Ángel Galvis Torres · Eliminación sucesiva

## Resultado de la revisión

- Versión entregada: `351ee78d2c8fcb26886849550c8256eed53b8cfe`.
- Función: `src/bandidos.py`, `sucesiva()`.
- Experimento entregado: 20 configuraciones y una matriz de 10 instancias de búsqueda.
- Parámetros del algoritmo: `seed=0`, `n0=1`, `eta=2`.
- Modelo: `Qwen/Qwen3-1.7B`; temperatura `0.0`; semilla del oráculo `1`.
- La caché adjunta tiene las mismas 300 entradas que `datos/cache_oraculo.json`.
- La reproducción local devuelve `(0, 0, 0, 0, 0)`, con 1/10 aciertos y 76 consultas contabilizadas en las rondas.
- La precisión sobre las 100 instancias está pendiente de la ejecución en Colab. Hay 10 respuestas de esta configuración en la caché y faltan 90.

Esta ejecución reproduce las **20 candidatas del experimento entregado**. El espacio completo del catálogo tiene 32.768 configuraciones. El bloque final muestra expresamente el tamaño del subespacio usado.

## 1. Preparar el notebook entregado

1. Abre [el notebook entregado en Colab](https://colab.research.google.com/github/MiguelGalvisTorres/proyecto_ada/blob/351ee78d2c8fcb26886849550c8256eed53b8cfe/notebook/proyecto_oraculo_G01.ipynb).
2. Guarda una copia en Drive para conservar las celdas y las salidas de la ejecución.
3. Selecciona **Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU**.
4. Ejecuta el bloque **«1 · Instalar y bajar los 3 archivos»** del notebook original. Espera el mensaje `LISTO`.
5. Reinicia la sesión cuando lo indique ese bloque.
6. Añade las siguientes **tres celdas de código** al notebook y ejecútalas en orden: A, B y C. Para esta corrida, ese es el recorrido después de la instalación.

Las celdas importan la función entregada. Los archivos base, los datos y la matriz original se toman del commit indicado. La caché original fija las mismas 20 candidatas en cada ejecución; las nuevas respuestas se guardan en Drive.

## 2. Celda A · Ejecutar la eliminación entregada y recuperar sus cinco índices

```python
from pathlib import Path
import hashlib
import json
import subprocess
import sys

REVISION = "351ee78d2c8fcb26886849550c8256eed53b8cfe"
REPO = Path("/content/proyecto_ada_grupal_351ee78")
URL_REPO = "https://github.com/MiguelGalvisTorres/proyecto_ada.git"

if not REPO.exists():
    subprocess.run(
        ["git", "clone", "--quiet", "--no-checkout", URL_REPO, str(REPO)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(REPO), "checkout", "--quiet", "--detach", REVISION],
        check=True,
    )

revision_actual = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
).strip()
assert revision_actual == REVISION, "La carpeta de Colab corresponde a otra revisión."

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "base"))

from experimentos.exp_5_tamanos import matriz_desde_cache
from src.bandidos import sucesiva
from oraculo import espacio, RANURAS

RUTA_ORIGINAL = REPO / "datos" / "cache_oraculo.json"
cache_original = json.loads(RUTA_ORIGINAL.read_text(encoding="utf-8"))
MODELO = "Qwen/Qwen3-1.7B"
SEMILLA_ORACULO = 1

# Misma matriz y mismos parámetros del experimento entregado.
R = matriz_desde_cache(str(RUTA_ORIGINAL), k=20, n=10, semilla="1")
assert len(R) == 20 and all(len(fila) == 10 for fila in R)
assert sum(map(sum, R)) == 14
resultado = sucesiva(R, seed=0, n0=1, eta=2)

# Recuperar el identificador de cada fila, con el mismo orden que usa
# matriz_desde_cache(). Esto permite traducir el brazo a una configuración.
por_hash = {}
for clave in cache_original:
    modelo_clave, huella, iid, semilla = clave.split("|")
    if modelo_clave == MODELO and semilla == str(SEMILLA_ORACULO):
        por_hash.setdefault(huella, set()).add(iid)

candidatos = [(h, ids) for h, ids in por_hash.items() if len(ids) >= 10]
candidatos.sort(key=lambda par: len(par[1]), reverse=True)
seleccion = candidatos[:20]
hash_ganador = seleccion[resultado.arm][0]

# espacio() enumera las configuraciones; aquí solo se calculan sus huellas.
# Esta traducción de identificadores no consulta el modelo.
coincidencias = []
for config in espacio():
    huella = hashlib.md5(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:8]
    if huella == hash_ganador:
        coincidencias.append(config)

assert len(coincidencias) == 1, "La huella debe identificar una sola configuración."
config_ganadora = coincidencias[0]

# Comprobar que la fila elegida corresponde a esas respuestas de la caché.
ids_comunes = set.intersection(*(ids for _, ids in seleccion))
assert len(ids_comunes) >= 10
ids_matriz = sorted(ids_comunes)[:10]
fila_identificada = [
    int(cache_original[f"{MODELO}|{hash_ganador}|{iid}|{SEMILLA_ORACULO}"][0])
    for iid in ids_matriz
]
assert fila_identificada == R[resultado.arm]

print("Eliminación sucesiva · experimento entregado")
print("Candidatas:", len(R))
print("Instancias de la matriz:", len(R[0]))
print("Configuración elegida:", config_ganadora)
print("Precisión en la matriz de 10:", f"{resultado.precision_real:.1%}")
print("Consultas contabilizadas en las rondas:", resultado.consultas)
print("Siguiente paso: evaluar esta configuración sobre las 100 de búsqueda.")
```

Resultado local verificado para esta celda:

```text
Configuración elegida: rol=0, estrategia=0, formato=0, estilo=0, cierre=0, temperatura=0.0
Precisión en la matriz de 10: 10.0%
Consultas contabilizadas en las rondas: 76
```

## 3. Celda B · Cargar la T4, los datos y la caché de Drive

```python
from google.colab import drive
import torch

assert torch.cuda.is_available(), "Selecciona T4 GPU y vuelve a iniciar la sesión."
print("GPU:", torch.cuda.get_device_name(0))
drive.mount("/content/drive")

CARPETA_DRIVE = Path("/content/drive/MyDrive/ADA_Oraculo/sustentacion_grupal_galvis")
CARPETA_DRIVE.mkdir(parents=True, exist_ok=True)
CACHE_GRUPAL = CARPETA_DRIVE / "cache_oraculo.json"

# Al repetir la corrida, conservar también las generaciones hechas antes.
cache_guardada = (
    json.loads(CACHE_GRUPAL.read_text(encoding="utf-8"))
    if CACHE_GRUPAL.exists()
    else {}
)
for clave, valor in cache_original.items():
    if clave in cache_guardada and cache_guardada[clave] != valor:
        raise ValueError(f"Respuesta distinta para una clave del experimento: {clave}")
    cache_guardada.setdefault(clave, valor)
CACHE_GRUPAL.write_text(json.dumps(cache_guardada), encoding="utf-8")

from ayudas import cargar_modelo, cargar_datos, dividir
from oraculo import Oraculo
from src.cache_oraculo import clave_cache

datos = cargar_datos(str(REPO / "base" / "datos_visibles.json"))
busqueda, validacion = dividir(datos)
assert len(busqueda) == 100 and len(validacion) == 87

modelo = cargar_modelo("qwen17b")
oraculo = Oraculo(
    modelo,
    busqueda,
    validacion,
    cache=str(CACHE_GRUPAL),
    max_new_tokens=384,
    lote=16,
    presupuesto=32_000_000,
)
assert oraculo.nombre_modelo == MODELO

claves_100 = [
    clave_cache(MODELO, config_ganadora, instancia, semilla=SEMILLA_ORACULO)
    for instancia in busqueda
]
pendientes_antes = sum(clave not in oraculo.cache for clave in claves_100)
print("Respuestas disponibles para la ganadora:", 100 - pendientes_antes)
print("Generaciones pendientes para completar las 100:", pendientes_antes)
print("Caché de esta ejecución:", CACHE_GRUPAL)
```

La primera ejecución debe indicar **10 respuestas disponibles y 90 pendientes**. Si se reanuda una corrida previa, el número pendiente puede ser menor.

## 4. Celda C · Evaluar las 100 e imprimir el bloque de la captura

```python
from datetime import datetime, timezone
import time

# El parámetro `busqueda` contiene las 100 instancias del split oficial.
pendientes_antes = sum(clave not in oraculo.cache for clave in claves_100)
inicio = time.perf_counter()
r100 = oraculo.evaluar(
    config_ganadora,
    busqueda,
    semilla=SEMILLA_ORACULO,
    desc="Grupal Galvis · 100 instancias de búsqueda",
)
segundos = time.perf_counter() - inicio

assert r100.n == 100
assert all(clave in oraculo.cache for clave in claves_100)
aciertos = sum(int(oraculo.cache[clave][0]) for clave in claves_100)
assert abs(r100.precision - aciertos / 100) < 1e-12

indices = ", ".join(f"{ranura}={config_ganadora[ranura]}" for ranura in RANURAS)
salida = "\n".join([
    "=" * 66,
    "SUSTENTACIÓN GRUPAL · PROYECTO ORÁCULO · G01",
    "Nombre: Miguel Ángel Galvis Torres",
    "Variante 1: Eliminación sucesiva (Successive Halving)",
    f"Configuración elegida: {indices}",
    f"Temperatura: {config_ganadora['temperatura']:.1f}",
    f"Precisión sobre las 100 instancias de búsqueda: {r100.precision:.1%} ({aciertos}/100)",
    f"Modelo: {MODELO} | Semilla del oráculo: {SEMILLA_ORACULO}",
    "Semilla de eliminación: 0 | n0: 1 | eta: 2",
    f"Candidatas del experimento entregado: {len(R)}",
    f"Instancias de la matriz usada para la eliminación: {len(R[0])}",
    f"Consultas contabilizadas en las rondas: {resultado.consultas}",
    f"Generaciones nuevas en esta evaluación final: {pendientes_antes}",
    f"Tiempo de evaluación final: {segundos:.1f} s",
    f"Versión del código: {REVISION}",
    f"Fecha UTC: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
    "=" * 66,
])

SALIDA_DRIVE = CARPETA_DRIVE / "salida_grupal_galvis.txt"
SALIDA_LOCAL = REPO / "sustentacion" / "salida_grupal_galvis.txt"
SALIDA_DRIVE.write_text(salida + "\n", encoding="utf-8")
SALIDA_LOCAL.parent.mkdir(parents=True, exist_ok=True)
SALIDA_LOCAL.write_text(salida + "\n", encoding="utf-8")

print(salida)
print("Respaldo en Drive:", SALIDA_DRIVE)
```

## 5. Captura que debes entregar

Al terminar la celda C, toma un pantallazo de su salida. Deben quedar legibles:

- Tu nombre completo.
- `Variante 1: Eliminación sucesiva`.
- Los cinco índices de la configuración.
- `Precisión sobre las 100 instancias de búsqueda: ... (.../100)`.
- El alcance del experimento: 20 candidatas.

Guarda la captura como `grupal_galvis.png`. El porcentaje final será el que imprima Colab después de terminar las 100 evaluaciones.

El texto de respaldo y la caché ampliada quedan en:

```text
Mi unidad/ADA_Oraculo/sustentacion_grupal_galvis/
├── cache_oraculo.json
└── salida_grupal_galvis.txt
```

Si Colab se desconecta, ejecuta nuevamente la preparación y las celdas A, B y C. La celda B recupera las respuestas que el oráculo alcanzó a guardar en Drive.

## Explicación breve para sustentar

> Ejecuté la eliminación sucesiva que entregamos sobre 20 candidatas, usando la matriz cacheada de 10 instancias. El algoritmo evalúa a los candidatos activos, ordena sus precisiones y conserva la mitad, con desempate por el menor índice. Los tamaños son 20, 10, 5, 2 y finalmente 1. Las muestras por ronda son 1, 2, 4 y 8, por lo que contabiliza 20×1 + 10×2 + 5×4 + 2×8 = 76 consultas. Después evalué la configuración elegida sobre las 100 instancias de búsqueda, con Qwen3-1.7B, temperatura 0.0 y semilla 1. El porcentaje mostrado corresponde a esa evaluación final.

Las 76 consultas son accesos contabilizados durante las rondas sobre respuestas cacheadas. Las generaciones nuevas de GPU pertenecen a la evaluación final. El riesgo de esta heurística es eliminar pronto una buena candidata por medirla con una muestra pequeña.

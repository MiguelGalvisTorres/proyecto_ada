# Individual · Miguel Ángel Galvis Torres · Eliminación sucesiva

- **Repositorio:** https://github.com/MiguelGalvisTorres/proyecto_ada
- **Rama:** `sustentacion-galvis`
- **Función modificada:** `src/bandidos.py::sucesiva()`
- **Alcance:** las 20 candidatas autorizadas por el profesor, según confirmó Miguel. Las tres reglas operan dentro de ese conjunto. La regla 1 solo prueba vecinas que también pertenezcan a las 20 y acepta la primera mejora; la regla 3 divide las 20 en dos listas de 10; las reglas 2 y 3 evalúan solo a sus dos finalistas sobre las 100.

## Ruta rápida para 30 minutos

La prioridad es dejar las tres evidencias completas. Ejecuta en este orden:

1. **Regla 2** — sus dos finalistas ya están en la caché de la grupal: termina en segundos.
2. **Regla 3** — su segunda finalista necesita unas 90 generaciones: 2–3 minutos.
3. **Regla 1** — como máximo evalúa 20 configuraciones, no 35 vecinas por pasada: 5–8 minutos con la caché que ya tienes.

Después de cada regla: captura, celda C y celda D. No borres la sesión.

## Recorrido en Colab

Usa el mismo notebook de la grupal y añade estas cuatro celdas al final.

- Si tu sesión de la grupal sigue activa, **detén la corrida anterior** y empieza por la celda A. Reutiliza el modelo que ya está cargado.
- Para una sesión nueva: activa T4, ejecuta el bloque 1 de instalación del notebook entregado, reinicia la sesión y continúa con la celda A.

Orden de trabajo:

1. Ejecuta **A** una vez para preparar el código, el modelo, la caché y los datos.
2. En **B**, selecciona `REGLA = 2` y espera a que termine toda la regla.
3. Toma la captura del bloque final y súbela con **C**.
4. Ejecuta **D** para hacer commit y push de esa corrida.
5. Repite B, C y D con `REGLA = 3` y después con `REGLA = 1`.

La caché se lee y amplía en la misma ubicación de Drive que usaste en la grupal:

```text
Mi unidad/ADA_Oraculo/sustentacion_grupal_galvis/cache_oraculo.json
```

La identidad y el orden de las 20 candidatas están fijados en `datos/experimento_grupal_galvis.json`. Las rondas usan la matriz original de 10 instancias; la comparación final y las vecinas autorizadas de la regla 1 se evalúan sobre las **100 instancias de búsqueda**. La caché se lee y amplía en esa misma ubicación.

## Celda A · Preparación

```python
from pathlib import Path
import hashlib
import importlib
import json
import subprocess
import sys

from google.colab import drive
import torch

RAMA_INDIVIDUAL = "sustentacion-galvis"
REPO_INDIVIDUAL = Path("/content/proyecto_ada_individual")
URL_INDIVIDUAL = "https://github.com/MiguelGalvisTorres/proyecto_ada.git"

assert torch.cuda.is_available(), "Selecciona T4 GPU en el entorno de ejecución."
drive.mount("/content/drive")

if not REPO_INDIVIDUAL.exists():
    subprocess.run([
        "git", "clone", "--quiet", "--branch", RAMA_INDIVIDUAL,
        "--single-branch", URL_INDIVIDUAL, str(REPO_INDIVIDUAL),
    ], check=True)
else:
    rama_actual = subprocess.check_output([
        "git", "-C", str(REPO_INDIVIDUAL), "branch", "--show-current",
    ], text=True).strip()
    assert rama_actual == RAMA_INDIVIDUAL, "Esta carpeta de Colab tiene otra rama."
    subprocess.run([
        "git", "-C", str(REPO_INDIVIDUAL), "pull", "--ff-only", "origin", RAMA_INDIVIDUAL,
    ], check=True)

REVISION_INDIVIDUAL = subprocess.check_output([
    "git", "-C", str(REPO_INDIVIDUAL), "rev-parse", "HEAD",
], text=True).strip()

# Cargar el código de esta rama aunque la sesión ya haya importado la grupal.
sys.path.insert(0, str(REPO_INDIVIDUAL))
sys.path.insert(0, str(REPO_INDIVIDUAL / "base"))
for nombre_modulo in ("src.bandidos", "src.cache_oraculo", "src", "ayudas", "oraculo"):
    sys.modules.pop(nombre_modulo, None)
importlib.invalidate_caches()

import src.bandidos as bandidos_ind
from src.cache_oraculo import construir_matriz
from ayudas import cargar_modelo, cargar_datos, dividir
from oraculo import Oraculo

assert Path(bandidos_ind.__file__).resolve() == (REPO_INDIVIDUAL / "src/bandidos.py").resolve()
meta_ind = json.loads(
    (REPO_INDIVIDUAL / "datos/experimento_grupal_galvis.json").read_text(encoding="utf-8")
)
ruta_datos_ind = REPO_INDIVIDUAL / "base/datos_visibles.json"
assert hashlib.sha256(ruta_datos_ind.read_bytes()).hexdigest() == meta_ind["sha256_datos_visibles"]

CACHE_INDIVIDUAL = Path(
    "/content/drive/MyDrive/ADA_Oraculo/sustentacion_grupal_galvis/cache_oraculo.json"
)
if not CACHE_INDIVIDUAL.exists():
    raise FileNotFoundError(f"Carga la caché ampliada de la grupal en {CACHE_INDIVIDUAL}")

# Validar el JSON antes de que el oráculo lo abra y conservar un respaldo.
cache_previo_ind = json.loads(CACHE_INDIVIDUAL.read_text(encoding="utf-8"))
respaldo_cache_ind = CACHE_INDIVIDUAL.with_name("cache_oraculo_respaldo.json")
if not respaldo_cache_ind.exists():
    respaldo_cache_ind.write_text(json.dumps(cache_previo_ind), encoding="utf-8")
print("Respuestas en la caché de Drive:", len(cache_previo_ind))

# La variable `modelo` ya existe si vienes de la grupal en la misma sesión.
modelo_ind = globals().get("modelo")
if modelo_ind is None:
    modelo_ind = cargar_modelo("qwen17b")
    modelo = modelo_ind
assert modelo_ind.nombre == meta_ind["modelo"], "Usa el mismo modelo de la grupal."

datos_ind = cargar_datos(str(ruta_datos_ind))
busqueda_ind, validacion_ind = dividir(datos_ind)
assert len(busqueda_ind) == 100 and len(validacion_ind) == 87
oraculo_ind = Oraculo(
    modelo_ind, busqueda_ind, validacion_ind,
    cache=str(CACHE_INDIVIDUAL), max_new_tokens=384, lote=16,
    presupuesto=32_000_000,
)
oraculo = oraculo_ind

configs_ind = meta_ind["configuraciones"]
por_id_ind = {str(x["id"]): x for x in busqueda_ind}
instancias_rondas_ind = [por_id_ind[i] for i in meta_ind["ids_instancias_eliminacion"]]
R_ind, faltantes_ind = construir_matriz(
    oraculo_ind, configs_ind, instancias_rondas_ind,
    semilla=meta_ind["semilla_oraculo"], permitir_generar=False,
)
assert not faltantes_ind, "La caché debe contener los 200 pares originales de las rondas."
assert hashlib.sha256(
    json.dumps(R_ind, separators=(",", ":")).encode()
).hexdigest() == meta_ind["sha256_matriz"], "La matriz debe coincidir con la grupal."

DRIVE_INDIVIDUAL = Path("/content/drive/MyDrive/ADA_Oraculo/sustentacion_individual_galvis")
SALIDAS_INDIVIDUAL = REPO_INDIVIDUAL / "sustentacion"
for carpeta in (DRIVE_INDIVIDUAL, SALIDAS_INDIVIDUAL):
    (carpeta / "capturas").mkdir(parents=True, exist_ok=True)

print("Preparado:", RAMA_INDIVIDUAL, REVISION_INDIVIDUAL[:7])
print("GPU:", torch.cuda.get_device_name(0))
print("Matriz de rondas:", len(R_ind), "x", len(R_ind[0]), "| aciertos:", sum(map(sum, R_ind)))
print("Evaluación final:", len(busqueda_ind), "instancias de búsqueda")
print("Caché reutilizada:", CACHE_INDIVIDUAL)
```

Debe mostrar **20 × 10, 14 aciertos**, además de 100 instancias para la evaluación final.

## Celda B · Ejecutar una regla completa y guardar su resultado

Cambia únicamente `REGLA` entre corridas. La regla 1 recorre como máximo las 20 configuraciones autorizadas y acepta la primera vecina que mejore; no explora las 35 combinaciones del catálogo. Las reglas 2 y 3 evalúan solo a sus dos finalistas. Las configuraciones ya completas en la caché se leen directamente, sin llamar al modelo, y una configuración incompleta genera únicamente sus pares faltantes.

```python
from datetime import datetime, timezone
import time

REGLA = 1  # Ejecutar con 1; después repetir esta celda con 2 y con 3.
assert REGLA in (1, 2, 3)

resultado_ind = None
evidencia_guardada_ind = False
inicio_ind = time.perf_counter()
resultado_ind = bandidos_ind.sucesiva(
    R_ind,
    seed=meta_ind["seed_eliminacion"], n0=meta_ind["n0"], eta=meta_ind["eta"],
    regla=REGLA, configs=configs_ind, oraculo=oraculo_ind,
    busqueda=busqueda_ind, semilla=meta_ind["semilla_oraculo"], verbose=True,
)
resultado_ind["segundos"] = time.perf_counter() - inicio_ind
resultado_ind["modelo"] = meta_ind["modelo"]
resultado_ind["revision_codigo"] = REVISION_INDIVIDUAL
resultado_ind["fecha_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
resultado_ind["estado"] = "completa"

descripciones_ind = {
    1: "Primera mejora de una ranura dentro de las 20 candidatas",
    2: "Dos finalistas y comparación sobre 100",
    3: "Dos listas de 10 y comparación de sus ganadoras",
}
indices_ind = ", ".join(
    f"{r}={resultado_ind['config'][r]}"
    for r in ("rol", "estrategia", "formato", "estilo", "cierre")
)
texto_ind = "\n".join([
    "=" * 68,
    "SUSTENTACIÓN INDIVIDUAL · PROYECTO ORÁCULO · G01",
    "Nombre: Miguel Ángel Galvis Torres",
    "Variante: Eliminación sucesiva (Successive Halving)",
    f"Regla {REGLA}: {descripciones_ind[REGLA]}",
    "Estado: ejecución completa",
    f"Configuración devuelta: {indices_ind}",
    f"Temperatura: {resultado_ind['config']['temperatura']:.1f}",
    f"Precisión sobre las 100 instancias de búsqueda: {resultado_ind['precision_100']:.1%} ({resultado_ind['aciertos']}/100)",
    f"Alcance: {resultado_ind['candidatas']} candidatas autorizadas",
    "Política de la regla 1: primera mejora dentro de las 20 candidatas"
    if REGLA == 1 else "Política de la regla 1: no aplica",
    f"Configuraciones distintas evaluadas sobre 100: {resultado_ind['configuraciones_evaluadas_100']}",
    f"Instancias de la matriz de rondas: {resultado_ind['instancias_eliminacion']}",
    f"Modelo: {meta_ind['modelo']} | Semilla del oráculo: {meta_ind['semilla_oraculo']}",
    f"Semilla de eliminación: {meta_ind['seed_eliminacion']} | n0: {meta_ind['n0']} | eta: {meta_ind['eta']}",
    f"Consultas de las rondas: {resultado_ind['consultas_eliminacion']}",
    f"Consultas nominales en evaluaciones de 100: {resultado_ind['consultas_evaluacion_100']}",
    f"Generaciones nuevas de GPU: {resultado_ind['consultas_nuevas']}",
    f"Tiempo de esta corrida: {resultado_ind['segundos']:.1f} s",
    f"Rama: {RAMA_INDIVIDUAL} | Revisión: {REVISION_INDIVIDUAL}",
    f"Fecha UTC: {resultado_ind['fecha_utc']}",
    "=" * 68,
])

# Solo se llega aquí cuando la regla termina y devuelve su evaluación de 100.
for carpeta in (DRIVE_INDIVIDUAL, SALIDAS_INDIVIDUAL):
    (carpeta / f"salida_regla{REGLA}.txt").write_text(texto_ind + "\n", encoding="utf-8")
    (carpeta / f"detalle_regla{REGLA}.json").write_text(
        json.dumps(resultado_ind, ensure_ascii=False, indent=2), encoding="utf-8"
    )

evidencia_guardada_ind = True
print(texto_ind)
print("Respaldo:", DRIVE_INDIVIDUAL / f"salida_regla{REGLA}.txt")
```

La salida final muestra tu nombre, la regla, la configuración y la precisión en 100. Toma la captura de ese bloque y guárdala en PNG.

## Celda C · Guardar la captura real de la corrida

Selecciona el PNG que acabas de tomar. Se copia con el nombre exigido a la carpeta de capturas y a Drive.

```python
from google.colab import files

assert evidencia_guardada_ind and isinstance(resultado_ind, dict), "Termina y guarda la corrida de la celda B."
regla_captura = resultado_ind["regla"]
assert resultado_ind["estado"] == "completa"
print(f"Selecciona la captura de la regla {regla_captura}.")
captura_subida = files.upload()
assert len(captura_subida) == 1, "Selecciona una sola captura PNG."
contenido_captura = next(iter(captura_subida.values()))
assert contenido_captura.startswith(b"\x89PNG\r\n\x1a\n"), "La captura debe estar en formato PNG."
for carpeta in (DRIVE_INDIVIDUAL, SALIDAS_INDIVIDUAL):
    (carpeta / "capturas" / f"regla{regla_captura}.png").write_bytes(contenido_captura)
print("Captura guardada:", SALIDAS_INDIVIDUAL / "capturas" / f"regla{regla_captura}.png")
```

## Celda D · Commit y push después de cada corrida

Para publicar desde Colab, usa un token de GitHub de tu cuenta con permiso **Contents: Read and write** para `MiguelGalvisTorres/proyecto_ada`. Introdúcelo en el campo oculto de la celda. La credencial se pasa a Git en memoria; la URL del remoto permanece sin credenciales.

```python
from getpass import getpass
import base64
import os

assert evidencia_guardada_ind and isinstance(resultado_ind, dict), "Termina y guarda la corrida de la celda B."
regla_publicar = resultado_ind["regla"]
assert resultado_ind["estado"] == "completa" and resultado_ind["n"] == 100
rama_publicar = subprocess.check_output([
    "git", "-C", str(REPO_INDIVIDUAL), "branch", "--show-current",
], text=True).strip()
assert rama_publicar == RAMA_INDIVIDUAL

archivos_publicar = [
    f"sustentacion/salida_regla{regla_publicar}.txt",
    f"sustentacion/detalle_regla{regla_publicar}.json",
    f"sustentacion/capturas/regla{regla_publicar}.png",
]
for archivo in archivos_publicar:
    assert (REPO_INDIVIDUAL / archivo).is_file(), f"Falta guardar {archivo}"

subprocess.run([
    "git", "-C", str(REPO_INDIVIDUAL), "config", "user.name", "Miguel Ángel Galvis Torres",
], check=True)
subprocess.run([
    "git", "-C", str(REPO_INDIVIDUAL), "config", "user.email", "MiguelGalvisTorres@users.noreply.github.com",
], check=True)
subprocess.run(["git", "-C", str(REPO_INDIVIDUAL), "add", "--", *archivos_publicar], check=True)
cambios_publicar = subprocess.run([
    "git", "-C", str(REPO_INDIVIDUAL), "diff", "--cached", "--quiet", "--", *archivos_publicar,
])
assert cambios_publicar.returncode in (0, 1)
if cambios_publicar.returncode == 1:
    subprocess.run([
        "git", "-C", str(REPO_INDIVIDUAL), "commit", "-m",
        f"Sustentacion Galvis: resultado completo regla {regla_publicar}",
        "--only", "--", *archivos_publicar,
    ], check=True)

token_publicar = getpass("Token de GitHub para publicar la corrida: ")
assert token_publicar, "Hace falta la credencial de tu cuenta para hacer push."
entorno_publicar = os.environ.copy()
entorno_publicar["GIT_TERMINAL_PROMPT"] = "0"
entorno_publicar["GIT_CONFIG_COUNT"] = "1"
entorno_publicar["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
entorno_publicar["GIT_CONFIG_VALUE_0"] = "AUTHORIZATION: basic " + base64.b64encode(
    ("x-access-token:" + token_publicar).encode()
).decode()
try:
    subprocess.run([
        "git", "-C", str(REPO_INDIVIDUAL), "push", "origin", RAMA_INDIVIDUAL,
    ], env=entorno_publicar, check=True)
finally:
    del token_publicar, entorno_publicar

print("Corrida publicada en: https://github.com/MiguelGalvisTorres/proyecto_ada/tree/sustentacion-galvis/sustentacion")
```

Repite B, C y D con la siguiente regla. Si la sesión se corta, vuelve a ejecutar A y la regla pendiente: el oráculo recupera de Drive las respuestas que alcanzó a guardar.

### Si no tienes token de GitHub a mano

No pierdas tiempo creándolo durante la sustentación. Ejecuta la celda B y la C, y descarga los tres archivos de la corrida:

```python
from google.colab import files

for archivo in (
    SALIDAS_INDIVIDUAL / f"salida_regla{resultado_ind['regla']}.txt",
    SALIDAS_INDIVIDUAL / f"detalle_regla{resultado_ind['regla']}.json",
    SALIDAS_INDIVIDUAL / "capturas" / f"regla{resultado_ind['regla']}.png",
):
    files.download(str(archivo))
```

Luego se copian a `sustentacion/` y se suben desde el repositorio local, que ya tiene la credencial de tu computador. La rama debe quedar con las tres salidas y las tres capturas.

## Qué entregar

- Enlace: **https://github.com/MiguelGalvisTorres/proyecto_ada**
- Rama: **`sustentacion-galvis`**
- En esa rama deben estar los tres `salida_reglaN.txt` y las tres capturas.
- Los `detalle_reglaN.json` respaldan las rondas, los finalistas, las mejoras y las evaluaciones realizadas.

La caché queda en Drive. `.gitignore` la excluye del árbol de la rama individual; los archivos de datos de la entrega permanecen en `base/datos_visibles.json`.

## Cómo explicar cada cambio

**Regla 1:** «Después de la eliminación, pruebo cambios de una sola ranura entre las 20 candidatas autorizadas. Cada una se mide sobre las mismas 100 instancias. Acepto la primera que suba la precisión y repito desde allí hasta que ninguna vecina autorizada suba. La precisión aumenta en cada movimiento aceptado, así que no hay ciclos. Al restringir el vecindario a las 20 candidatas, la regla evalúa como máximo 20 configuraciones y cabe en el tiempo de la sustentación».

**Regla 2:** «La eliminación conserva dos finalistas. Los evalúo sobre las 100 instancias y devuelvo el de mayor precisión. En empate, conservo el de menor índice en la lista original».

**Regla 3:** «Divido las 20 candidatas autorizadas en dos listas de 10. Cada lista reinicia sus rondas con la misma semilla. Comparo sus dos ganadoras sobre las 100 instancias y devuelvo la mejor».

La modificación del algoritmo está dentro de `sucesiva()`. `evaluar_100` es un auxiliar local de esa misma función. Las celdas de esta guía cargan datos, invocan esa función y conservan las evidencias.

## Comprobación local del código

Desde la raíz del repositorio:

```bash
python -B -m unittest discover -s tests -v
```

Las pruebas usan un oráculo controlado con datos sintéticos para comprobar las tres reglas, los empates, la terminación y la evaluación en 100. Las evidencias de entrega se producen exclusivamente con las corridas reales de Colab.

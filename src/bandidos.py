"""
Reparto de presupuesto: uniforme y UCB1 sobre una matriz de recompensas 0/1.

La matriz R tiene forma (K, n): R[c][i] = 1 si la configuración c resuelve
la instancia i. Se construye a partir de respuestas reales cacheadas.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass
class ResultadoBandido:
    arm: int
    media_empirica: float
    precision_real: float
    consultas: int
    medias: list[float]
    conteos: list[int]


def _medias(sumas: Sequence[float], conteos: Sequence[int]) -> list[float]:
    return [sumas[c] / conteos[c] if conteos[c] else 0.0 for c in range(len(sumas))]


def _mejor_por_media(medias: Sequence[float]) -> int:
    return max(range(len(medias)), key=lambda c: (medias[c], -c))


def reparto_uniforme(R: Sequence[Sequence[int]], B: int, seed: int = 0) -> ResultadoBandido:
    K = len(R)
    n = len(R[0])
    rng = random.Random(seed)
    orden = list(range(K))
    rng.shuffle(orden)
    cuotas = [B // K] * K
    for i in range(B % K):
        cuotas[orden[i]] += 1

    sumas = [0.0] * K
    conteos = [0] * K
    for c in range(K):
        for _ in range(cuotas[c]):
            j = rng.randrange(n)
            sumas[c] += R[c][j]
            conteos[c] += 1

    medias = _medias(sumas, conteos)
    arm = _mejor_por_media(medias)
    precision_real = sum(R[arm]) / n
    return ResultadoBandido(arm, medias[arm], precision_real, B, medias, conteos)


def sucesiva(
    R: Sequence[Sequence[int]],
    seed: int = 0,
    n0: int = 1,
    eta: int = 2,
    *,
    regla: int | None = None,
    configs: Sequence[dict[str, int | float]] | None = None,
    oraculo: object | None = None,
    busqueda: Sequence[dict[str, object]] | None = None,
    semilla: int = 1,
    verbose: bool = False,
) -> ResultadoBandido | dict[str, object]:
    """
    Successive Halving: en cada ronda duplica la muestra y conserva 1/eta.

    Sin regla conserva la interfaz de la entrega: devuelve ResultadoBandido
    sobre R. R contiene las mismas filas e instancias del experimento grupal.

    Para la individual, configs identifica esas filas, busqueda contiene las
    100 instancias oficiales y oraculo evalúa las configuraciones completas:
    1: primera mejora por cambios de una ranura dentro de configs, hasta que
       ninguna vecina de ese conjunto autorizado mejore;
    2: conserva dos finalistas y compara su precisión sobre las 100;
    3: divide las candidatas en dos listas y compara sus ganadoras sobre 100.
    Las reglas devuelven un dict con config, precision_100 y las trazas.
    seed controla las rondas; semilla controla las respuestas del oráculo.
    """
    K = len(R)
    if K == 0 or len(R[0]) == 0:
        raise ValueError("R no puede estar vacía")
    n = len(R[0])
    if any(len(fila) != n for fila in R):
        raise ValueError("Las filas de R deben tener el mismo tamaño")
    if type(n0) is not int or n0 < 1 or type(eta) is not int or eta < 2:
        raise ValueError("n0 debe ser un entero positivo y eta un entero >= 2")

    ranuras = ("rol", "estrategia", "formato", "estilo", "cierre")
    if regla is not None:
        if type(regla) is not int or regla not in (1, 2, 3):
            raise ValueError("regla debe ser 1, 2 o 3")
        if eta != 2:
            raise ValueError("Las tres reglas de la sustentación usan eta=2")
        if configs is None or len(configs) != K:
            raise ValueError("configs debe identificar, en orden, cada fila de R")
        if oraculo is None or not callable(getattr(oraculo, "evaluar", None)):
            raise ValueError("Hace falta el oráculo para evaluar sobre las 100")
        if busqueda is None or len(busqueda) != 100:
            raise ValueError("La evaluación final requiere 100 instancias de búsqueda")
        if any(x.get("split") != "busqueda" or "id" not in x for x in busqueda):
            raise ValueError("Todas las instancias deben pertenecer al split busqueda")
        if len({str(x["id"]) for x in busqueda}) != 100:
            raise ValueError("Las 100 instancias deben tener identificadores distintos")
        if any(valor not in (0, 1) for fila in R for valor in fila):
            raise ValueError("R debe contener recompensas 0/1 completas")
        if regla in (2, 3) and K < 2:
            raise ValueError("Las reglas 2 y 3 requieren al menos dos candidatas")
        for cfg in configs:
            if set(cfg) != set(ranuras) | {"temperatura"}:
                raise ValueError("Cada config debe tener cinco ranuras y temperatura")
            if any(type(cfg[r]) is not int or not 0 <= cfg[r] < 8 for r in ranuras):
                raise ValueError("Los índices de las ranuras deben estar entre 0 y 7")
            if cfg["temperatura"] != 0.0:
                raise ValueError("Eliminación sucesiva usa temperatura 0.0")
        if len({tuple(cfg[r] for r in ranuras) for cfg in configs}) != K:
            raise ValueError("Las configuraciones candidatas deben ser distintas")
        configs = [dict(cfg, temperatura=0.0) for cfg in configs]
        busqueda = list(busqueda)

    grupos = [list(range(K))]
    if regla == 3:
        # Con las 20 candidatas autorizadas: primeras 10 y últimas 10.
        mitad = K // 2
        grupos = [list(range(mitad)), list(range(mitad, K))]

    pulls = 0
    conteos = [0] * K
    finalistas = []
    rondas = []
    for numero_grupo, grupo in enumerate(grupos, start=1):
        activos = list(grupo)
        # Cada lista de la regla 3 ejecuta su propia eliminación con la misma semilla.
        rng = random.Random(seed)
        ronda = 0
        while len(activos) > 1:
            n_r = min(n, n0 * (eta ** ronda))
            inds = rng.sample(range(n), n_r)
            ranking = []
            for c in activos:
                media = sum(R[c][j] for j in inds) / len(inds)
                ranking.append((media, -c, c))
            consultas_ronda = len(activos) * n_r
            pulls += consultas_ronda
            for c in activos:
                conteos[c] += n_r
            ranking.sort(reverse=True)
            conservar = max(1, len(activos) // eta)
            if regla == 2:
                conservar = max(2, conservar)
            siguientes = [c for _, _, c in ranking[:conservar]]
            if regla is not None:
                rondas.append({
                    "grupo": numero_grupo,
                    "ronda": ronda + 1,
                    "activos": list(activos),
                    "columnas": list(inds),
                    "conservados": list(siguientes),
                    "consultas": consultas_ronda,
                })
                if verbose:
                    print(f"Grupo {numero_grupo}, ronda {ronda + 1}: "
                          f"{len(activos)} -> {len(siguientes)}, muestra={n_r}", flush=True)
            activos = siguientes
            ronda += 1
            if regla == 2 and len(activos) == 2:
                break
        finalistas.extend(activos)

    if regla is None:
        arm = finalistas[0]
        medias_todas = [sum(R[c]) / n for c in range(K)]
        return ResultadoBandido(
            arm=arm,
            media_empirica=medias_todas[arm],
            precision_real=medias_todas[arm],
            consultas=pulls,
            medias=medias_todas,
            conteos=conteos,
        )

    try:
        from src.cache_oraculo import clave_cache
    except ImportError:  # bandidos.py importado con src/ directamente en sys.path
        from cache_oraculo import clave_cache

    cache_antes = len(getattr(oraculo, "cache", {}))
    precisiones = {}
    evaluaciones = []

    def evaluar_100(cfg):
        # La caché persistente del oráculo permite reanudar después de un corte.
        # Este memo evita repetir también la lectura de una configuración completa.
        indices = tuple(cfg[r] for r in ranuras)
        if indices not in precisiones:
            nombre_modelo = getattr(oraculo, "nombre_modelo", None)
            cache = getattr(oraculo, "cache", {})
            claves = [
                clave_cache(nombre_modelo, cfg, x, semilla) for x in busqueda
            ] if nombre_modelo else []
            faltantes = sum(clave not in cache for clave in claves) if claves else None
            if verbose and faltantes is not None:
                print(f"  {indices}: caché {100 - faltantes}/100, "
                      f"generaciones pendientes {faltantes}", flush=True)
            if faltantes == 0:
                # Las reglas 2 y 3 suelen encontrar sus finalistas ya cacheados.
                # Leer los 100 resultados reales directamente evita llamar al modelo.
                valores = [cache[clave][0] for clave in claves]
                if any(valor not in (0, 1) for valor in valores):
                    raise ValueError("La caché debe contener recompensas 0/1")
                aciertos = sum(int(valor) for valor in valores)
            else:
                r = oraculo.evaluar(
                    dict(cfg), busqueda, semilla=semilla,
                    desc=f"Regla {regla} · {indices}",
                )
                if r.n != 100 or not math.isfinite(r.precision) or not 0 <= r.precision <= 1:
                    raise ValueError("El oráculo debe devolver una precisión válida sobre 100")
                aciertos = round(r.precision * 100)
                if not math.isclose(r.precision, aciertos / 100, abs_tol=1e-12):
                    raise ValueError("La precisión debe corresponder a aciertos enteros de 100")
            precisiones[indices] = aciertos / 100
            evaluaciones.append({
                "config": dict(cfg), "precision_100": aciertos / 100,
                "aciertos": aciertos, "n": 100,
            })
            if verbose:
                print(f"  {indices}: {aciertos}/100 ({aciertos / 100:.1%})", flush=True)
        return precisiones[indices]

    finalistas_100 = [
        {"arm": c, "config": dict(configs[c]), "precision_100": evaluar_100(configs[c])}
        for c in finalistas
    ]
    elegido = max(finalistas_100, key=lambda f: (f["precision_100"], -f["arm"]))
    actual = dict(elegido["config"])
    precision = elegido["precision_100"]
    mejoras = [{"config": dict(actual), "precision_100": precision}]

    if regla == 1:
        # Primera mejora dentro del subespacio autorizado. Mantener el orden
        # original de configs hace reproducible el camino. El memo asegura que
        # se evalúen como máximo K configuraciones distintas sobre las 100.
        if verbose:
            print(f"Regla 1: primera mejora, vecindario restringido a {K} candidatas.", flush=True)
        while True:
            for vecina in configs:
                if sum(vecina[r] != actual[r] for r in ranuras) != 1:
                    continue
                p = evaluar_100(vecina)
                if p > precision:
                    actual, precision = dict(vecina), p
                    mejoras.append({"config": dict(actual), "precision_100": precision})
                    if verbose:
                        print(f"Mejora aceptada: {actual} -> {precision:.1%}", flush=True)
                    break  # Aceptar ahora y buscar desde la nueva configuración.
            else:
                break  # Ninguna vecina del conjunto autorizado mejoró.

    return {
        "regla": regla,
        "config": dict(actual),
        "precision_100": precision,
        "aciertos": round(precision * 100),
        "n": 100,
        "candidatas": K,
        "alcance": "configuraciones_recibidas",
        "politica_regla1": "primera_mejora_en_subespacio" if regla == 1 else None,
        "configuraciones_evaluadas_100": len(evaluaciones),
        "instancias_eliminacion": n,
        "seed_eliminacion": seed,
        "semilla_oraculo": semilla,
        "n0": n0,
        "eta": eta,
        "consultas_eliminacion": pulls,
        "consultas_evaluacion_100": 100 * len(evaluaciones),
        "consultas_nuevas": len(getattr(oraculo, "cache", {})) - cache_antes,
        "finalistas": finalistas_100,
        "rondas": rondas,
        "mejoras": mejoras,
        "evaluaciones_100": evaluaciones,
    }


def ucb1(R: Sequence[Sequence[int]], B: int, seed: int = 0) -> ResultadoBandido:
    K = len(R)
    n = len(R[0])
    if B <= 0:
        raise ValueError("B debe ser positivo")
    rng = random.Random(seed)
    sumas = [0.0] * K
    conteos = [0] * K

    if B < K:
        orden = list(range(K))
        rng.shuffle(orden)
        for c in orden[:B]:
            j = rng.randrange(n)
            sumas[c] += R[c][j]
            conteos[c] += 1
    else:
        for c in range(K):
            j = rng.randrange(n)
            sumas[c] += R[c][j]
            conteos[c] += 1
        for t in range(K, B):
            mejor_c = max(
                range(K),
                key=lambda c: (
                    sumas[c] / conteos[c] + math.sqrt(2.0 * math.log(t) / conteos[c]),
                    -c,
                ),
            )
            j = rng.randrange(n)
            sumas[mejor_c] += R[mejor_c][j]
            conteos[mejor_c] += 1

    medias = _medias(sumas, conteos)
    # Criterio: el brazo más tirado; empate por media y luego menor índice.
    arm = max(range(K), key=lambda c: (conteos[c], medias[c], -c))
    precision_real = sum(R[arm]) / n
    return ResultadoBandido(arm, medias[arm], precision_real, B, medias, conteos)

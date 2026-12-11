"""
Búsqueda por coordenadas para el Proyecto Oráculo.

La idea es ajustar una ranura a la vez: se dejan cuatro fijas, se prueban
las ocho opciones de la quinta y se conserva la mejor. Se repiten pasadas
y reinicios para reducir el riesgo de quedar en un óptimo local.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")
OPCIONES = tuple(range(8))


@dataclass
class ResultadoCoordenadas:
    mejor_config: dict[str, Any]
    mejor_precision: float
    historial: list[float] = field(default_factory=list)
    evaluaciones: list[dict[str, Any]] = field(default_factory=list)
    instancias_screening: list[dict[str, Any]] = field(default_factory=list)
    segundos: float = 0.0


def _config(indices: Sequence[int], temperatura: float = 0.0) -> dict[str, Any]:
    cfg = {ranura: int(indices[j]) for j, ranura in enumerate(RANURAS)}
    cfg["temperatura"] = float(temperatura)
    return cfg


def _evaluar(
    oraculo: Any,
    config: dict[str, Any],
    instancias: Sequence[dict[str, Any]],
    registro: list[dict[str, Any]],
) -> Any:
    r = oraculo.evaluar(config, instancias, semilla=1)
    registro.append({
        "config": tuple(config[ranura] for ranura in RANURAS),
        "precision": r.precision,
        "n": r.n,
    })
    return r


def buscar_coordenadas(
    oraculo: Any,
    busqueda: Sequence[dict[str, Any]],
    n_screen: int = 20,
    max_pasadas: int = 2,
    reinicios: int = 2,
    max_evaluaciones: int | None = None,
    seed: int = 1,
    verbose: bool = True,
) -> ResultadoCoordenadas:
    """
    Busca una configuración con ascenso por coordenadas.

    Parámetros
    ----------
    oraculo:
        Instancia de oraculo.Oraculo ya creada (modelo real).
    busqueda:
        Lista de instancias de búsqueda. Se usa una muestra de n_screen para
        acelerar y luego las 100 para los tres finalistas.
    n_screen:
        Número de instancias para el screening.
    max_pasadas:
        Pasadas máximas por reinicio.
    reinicios:
        Número de puntos de partida.
    max_evaluaciones:
        Tope opcional de configuraciones evaluadas en el screening.
    """
    if not busqueda:
        raise ValueError("busqueda no puede estar vacía")
    if n_screen <= 0:
        raise ValueError("n_screen debe ser positivo")

    rng_muestra = random.Random(0)
    instancias = list(busqueda)
    if n_screen < len(instancias):
        instancias = rng_muestra.sample(instancias, n_screen)

    registro: list[dict[str, Any]] = []
    historial: list[float] = []
    inicio = time.perf_counter()

    rng = random.Random(seed)
    inicios = [{ranura: 0 for ranura in RANURAS}]
    for _ in range(max(0, reinicios - 1)):
        inicios.append({ranura: rng.randrange(len(OPCIONES)) for ranura in RANURAS})

    mejor_global: tuple[float, dict[str, Any]] | None = None

    for numero, inicio_cfg in enumerate(inicios, start=1):
        actual = dict(inicio_cfg)
        actual["temperatura"] = 0.0
        r = _evaluar(oraculo, actual, instancias, registro)
        historial.append(r.precision)
        mejor_local = (r.precision, dict(actual))
        if verbose:
            print(f"Reinicio {numero}/{reinicios}  inicio {tuple(actual[x] for x in RANURAS)} -> {r.precision:.1%}")

        for pasada in range(1, max_pasadas + 1):
            mejoro = False
            for ranura in RANURAS:
                base = actual[ranura]
                mejor_opcion = base
                mejor_prec = mejor_local[0]

                for opcion in OPCIONES:
                    if opcion == base:
                        continue
                    if max_evaluaciones is not None and len(registro) >= max_evaluaciones:
                        break
                    candidato = dict(actual)
                    candidato[ranura] = opcion
                    rr = _evaluar(oraculo, candidato, instancias, registro)
                    historial.append(rr.precision)
                    if rr.precision > mejor_prec:
                        mejor_opcion = opcion
                        mejor_prec = rr.precision

                if mejor_opcion != base:
                    actual[ranura] = mejor_opcion
                    mejor_local = (mejor_prec, dict(actual))
                    mejoro = True
                    if verbose:
                        print(f"  pasada {pasada}  {ranura} -> {mejor_opcion}  {mejor_prec:.1%}")

                if max_evaluaciones is not None and len(registro) >= max_evaluaciones:
                    break

            if not mejoro or (max_evaluaciones is not None and len(registro) >= max_evaluaciones):
                break

        if mejor_global is None or mejor_local[0] > mejor_global[0]:
            mejor_global = mejor_local

    # Desempatar los tres mejores sobre las 100 instancias.
    vistos: dict[tuple[int, ...], float] = {}
    for fila in registro:
        cfg = tuple(fila["config"])
        if cfg not in vistos or fila["precision"] > vistos[cfg]:
            vistos[cfg] = fila["precision"]

    top = sorted(vistos.items(), key=lambda kv: kv[1], reverse=True)[:3]
    finalistas: list[tuple[float, dict[str, Any]]] = []
    for cfg_tuple, _ in top:
        cfg = _config(cfg_tuple)
        rr = _evaluar(oraculo, cfg, busqueda, registro)
        finalistas.append((rr.precision, cfg))
        if verbose:
            print(f"  finalista {cfg_tuple} -> {rr.precision:.1%}")

    if finalistas:
        mejor_global = max(finalistas, key=lambda x: x[0])

    segundos = time.perf_counter() - inicio
    mejor_precision, mejor_config = mejor_global if mejor_global else (0.0, _config([0] * len(RANURAS)))

    return ResultadoCoordenadas(
        mejor_config=mejor_config,
        mejor_precision=mejor_precision,
        historial=historial,
        evaluaciones=registro,
        instancias_screening=instancias,
        segundos=segundos,
    )

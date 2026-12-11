"""
Algoritmo exacto de referencia para el Proyecto Oráculo.

Enumeración exhaustiva sobre un subespacio controlado del catálogo:
k opciones por ranura (k <= 8) y las 5 ranuras. No modifica oraculo.py.
"""
from __future__ import annotations

import csv
import itertools
import time
from dataclasses import dataclass
from typing import Any, Sequence

RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")


@dataclass
class ResultadoExacto:
    mejor_config: dict[str, Any]
    mejor_precision: float
    configuraciones: int
    consultas_nominales: int
    consultas_nuevas: int
    segundos: float
    tabla: list[dict[str, Any]]


def _config(indices: Sequence[int], temperatura: float = 0.0) -> dict[str, Any]:
    cfg = {ranura: int(indices[j]) for j, ranura in enumerate(RANURAS)}
    cfg["temperatura"] = float(temperatura)
    return cfg


def enumerar_subespacio(
    oraculo: Any,
    instancias: Sequence[dict[str, Any]],
    k: int = 3,
    temperatura: float = 0.0,
    guardar_csv: str | None = None,
    verbose: bool = True,
) -> ResultadoExacto:
    """
    Evalúa todas las configuraciones con opciones 0..k-1 en las 5 ranuras.

    Parámetros
    ----------
    oraculo:
        Instancia de oraculo.Oraculo ya creada (modelo real o caché).
    instancias:
        Lista de instancias de busqueda sobre las que se mide.
    k:
        Número de opciones por ranura (2..8). Para el experimento exacto se
        recomienda 2, 3 o 4; el espacio completo es k=8.
    guardar_csv:
        Ruta opcional para guardar la tabla de resultados.
    """
    if not 2 <= k <= 8:
        raise ValueError("k debe estar entre 2 y 8")
    if not instancias:
        raise ValueError("instancias no puede estar vacío")

    configuraciones = list(itertools.product(range(k), repeat=len(RANURAS)))
    cache_antes = len(oraculo.cache)
    inicio = time.perf_counter()
    tabla: list[dict[str, Any]] = []
    mejor_config = None
    mejor_precision = -1.0

    for numero, indices in enumerate(configuraciones, start=1):
        cfg = _config(indices, temperatura)
        r = oraculo.evaluar(cfg, instancias, semilla=1)
        tabla.append({
            "config": indices,
            "precision": r.precision,
            "n": r.n,
        })
        if r.precision > mejor_precision:
            mejor_precision = r.precision
            mejor_config = cfg
        if verbose and (numero % max(1, len(configuraciones) // 10) == 0):
            print(f"  exacto {numero}/{len(configuraciones)}  mejor {mejor_precision:.1%}")

    segundos = time.perf_counter() - inicio
    consultas_nuevas = len(oraculo.cache) - cache_antes
    consultas_nominales = len(configuraciones) * len(instancias)

    if guardar_csv:
        with open(guardar_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["config", "precision", "n"])
            w.writeheader()
            w.writerows(tabla)

    return ResultadoExacto(
        mejor_config=mejor_config or {},
        mejor_precision=mejor_precision,
        configuraciones=len(configuraciones),
        consultas_nominales=consultas_nominales,
        consultas_nuevas=consultas_nuevas,
        segundos=segundos,
        tabla=tabla,
    )

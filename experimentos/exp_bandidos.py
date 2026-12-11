"""
Experimento de reparto de presupuesto sobre la caché real.

Uso en Colab (después de la búsqueda):

    from experimentos.exp_bandidos import correr_bandidos
    correr_bandidos(oraculo, configs, INSTANCIAS, B_values=[100, 200, 400], seeds=range(30))
"""
from __future__ import annotations

import csv
import os
from typing import Any, Iterable, Sequence

from src.bandidos import reparto_uniforme, ucb1
from src.cache_oraculo import construir_matriz


def correr_bandidos(
    oraculo: Any,
    configs: Sequence[dict[str, Any]],
    instancias: Sequence[dict[str, Any]],
    B_values: Iterable[int] = (100, 200, 400),
    seeds: Iterable[int] = range(30),
    salida: str = "resultados/bandidos.csv",
    permitir_generar: bool = False,
):
    R, faltantes = construir_matriz(
        oraculo, configs, instancias, permitir_generar=permitir_generar
    )
    if faltantes:
        raise RuntimeError(
            f"Faltan {len(faltantes)} pares en la caché. "
            "Usa configs/instancias ya evaluadas o permitir_generar=True."
        )
    matriz = [[int(x) for x in fila] for fila in R]
    filas = []
    for B in B_values:
        for seed in seeds:
            ru = reparto_uniforme(matriz, B, seed)
            rb = ucb1(matriz, B, seed)
            filas.append({
                "B": B,
                "seed": seed,
                "uniforme_arm": ru.arm,
                "uniforme_precision": ru.precision_real,
                "uniforme_media": ru.media_empirica,
                "ucb1_arm": rb.arm,
                "ucb1_precision": rb.precision_real,
                "ucb1_media": rb.media_empirica,
            })

    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"Resultados guardados en {salida}")
    return filas

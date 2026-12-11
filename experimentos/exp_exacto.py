"""
Experimento del algoritmo exacto.

Uso en Colab (después de crear oraculo y busqueda):

    from experimentos.exp_exacto import correr_exacto
    resultados = correr_exacto(oraculo, busqueda, n=2, k=3)
"""
from __future__ import annotations

import os
from typing import Any, Sequence

from src.exacto import enumerar_subespacio


def correr_exacto(
    oraculo: Any,
    busqueda: Sequence[dict[str, Any]],
    n: int = 2,
    k: int = 3,
    salida: str = "resultados/exacto.csv",
):
    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    instancias = list(busqueda[:n])
    resultado = enumerar_subespacio(oraculo, instancias, k=k, guardar_csv=salida)
    print()
    print(f"Exacto: k={k}, |C|={k**5}, n={n}")
    print(f"Mejor precisión: {resultado.mejor_precision:.1%}")
    print(f"Mejor configuración: {resultado.mejor_config}")
    print(f"Consultas nominales: {resultado.consultas_nominales}")
    print(f"Consultas nuevas: {resultado.consultas_nuevas}")
    print(f"Tiempo: {resultado.segundos:.1f} s")
    return resultado

"""
Experimento de búsqueda por coordenadas.

Uso en Colab (después de crear oraculo y busqueda):

    from experimentos.exp_coordenadas import correr_coordenadas
    resultado = correr_coordenadas(oraculo, busqueda, n_screen=20, max_evaluaciones=40)
"""
from __future__ import annotations

from typing import Any, Sequence

from src.coordenadas import buscar_coordenadas


def correr_coordenadas(
    oraculo: Any,
    busqueda: Sequence[dict[str, Any]],
    n_screen: int = 20,
    max_pasadas: int = 2,
    reinicios: int = 2,
    max_evaluaciones: int | None = 40,
    seed: int = 1,
):
    resultado = buscar_coordenadas(
        oraculo,
        busqueda,
        n_screen=n_screen,
        max_pasadas=max_pasadas,
        reinicios=reinicios,
        max_evaluaciones=max_evaluaciones,
        seed=seed,
    )
    print()
    print("Mejor configuración:", resultado.mejor_config)
    print("Precisión (100):", f"{resultado.mejor_precision:.1%}")
    print("Evaluaciones de screening:", len(resultado.evaluaciones))
    print("Tiempo:", f"{resultado.segundos:.1f} s")
    return resultado

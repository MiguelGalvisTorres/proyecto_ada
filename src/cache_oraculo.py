"""
Construye la matriz de recompensas 0/1 desde la caché real de oraculo.py.
No genera respuestas nuevas salvo que se pida explícitamente.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

try:
    from oraculo import _id_config
except Exception:
    def _id_config(config: dict[str, Any]) -> str:
        return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


def clave_cache(nombre_modelo: str, config: dict[str, Any], instancia: dict[str, Any], semilla: int = 1) -> str:
    return f"{nombre_modelo}|{_id_config(config)}|{instancia['id']}|{semilla}"


def recompensa(
    oraculo: Any,
    config: dict[str, Any],
    instancia: dict[str, Any],
    semilla: int = 1,
    permitir_generar: bool = False,
) -> int:
    clave = clave_cache(oraculo.nombre_modelo, config, instancia, semilla)
    if clave in oraculo.cache:
        return int(oraculo.cache[clave][0])
    if not permitir_generar:
        raise KeyError(f"Par no cacheado: {config} / instancia {instancia['id']}")
    r = oraculo.evaluar(config, [instancia], semilla=semilla)
    return int(r.precision >= 0.5)


def construir_matriz(
    oraculo: Any,
    configs: Sequence[dict[str, Any]],
    instancias: Sequence[dict[str, Any]],
    semilla: int = 1,
    permitir_generar: bool = False,
) -> tuple[list[list[int | None]], list[tuple[int, Any]]]:
    """
    Devuelve (matriz, faltantes). Las filas son configuraciones y las columnas
    son instancias. Si falta un par y permitir_generar=False, se marca None.
    """
    matriz: list[list[int | None]] = []
    faltantes: list[tuple[int, Any]] = []
    for i, cfg in enumerate(configs):
        fila: list[int | None] = []
        for inst in instancias:
            try:
                fila.append(recompensa(oraculo, cfg, inst, semilla, permitir_generar))
            except KeyError:
                fila.append(None)
                faltantes.append((i, inst["id"]))
        matriz.append(fila)
    return matriz, faltantes

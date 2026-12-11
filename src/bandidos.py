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
) -> ResultadoBandido:
    """
    Successive Halving: en cada ronda duplica la muestra y conserva 1/eta.

    No usa un presupuesto B explícito; se detiene cuando queda un brazo.
    Devuelve el brazo elegido, su precisión real y las consultas usadas.
    """
    K = len(R)
    n = len(R[0])
    if K == 0 or n == 0:
        raise ValueError("R no puede estar vacía")
    activos = list(range(K))
    rng = random.Random(seed)
    ronda = 0
    pulls = 0
    conteos = [0] * K
    while len(activos) > 1:
        n_r = min(n, n0 * (eta ** ronda))
        if n_r <= 0:
            break
        if n_r <= n:
            inds = rng.sample(range(n), n_r)
        else:
            inds = rng.choices(range(n), k=n_r)
        ranking = []
        for c in activos:
            media = sum(R[c][j] for j in inds) / len(inds)
            ranking.append((media, -c, c))
        pulls += len(activos) * n_r
        for c in activos:
            conteos[c] += n_r
        ranking.sort(reverse=True)
        conservar = max(1, len(activos) // eta)
        activos = [c for _, _, c in ranking[:conservar]]
        ronda += 1
    arm = activos[0]
    medias_todas = [sum(R[c]) / n for c in range(K)]
    return ResultadoBandido(
        arm=arm,
        media_empirica=medias_todas[arm],
        precision_real=medias_todas[arm],
        consultas=pulls,
        medias=medias_todas,
        conteos=conteos,
    )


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

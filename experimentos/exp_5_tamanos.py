"""
Experimento de 5 tamaños: uniforme, UCB1 y Successive Halving contra n.

No necesita GPU ni modelo. Reconstruye una matriz real de recompensas 0/1
(20 configuraciones x 10 instancias) a partir de la caché del oráculo y mide,
para n = 2, 4, 6, 8, 10 (B = K * n), el tiempo de CPU, la precisión real del
brazo elegido y las consultas usadas.

Uso local (desde la raíz del repo):
    python -m experimentos.exp_5_tamanos datos/cache_oraculo.json

Uso en Colab:
    from experimentos.exp_5_tamanos import correr_5_tamanos
    correr_5_tamanos("datos/cache_oraculo.json")
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from collections import Counter

from src.bandidos import reparto_uniforme, sucesiva, ucb1

N_VALUES = (2, 4, 6, 8, 10)


def matriz_desde_cache(ruta_cache: str, k: int = 20, n: int = 10, semilla: str = "1"):
    """Devuelve R (k x n) con recompensas 0/1 reales tomadas de la caché."""
    with open(ruta_cache, encoding="utf-8") as f:
        cache = json.load(f)
    modelo = next(iter(cache)).split("|")[0]
    por_config: dict[str, set[str]] = {}
    for clave in cache:
        partes = clave.split("|")
        if len(partes) == 4 and partes[0] == modelo and partes[3] == semilla:
            por_config.setdefault(partes[1], set()).add(partes[2])

    candidatos = [(h, ids) for h, ids in por_config.items() if len(ids) >= n]
    candidatos.sort(key=lambda x: len(x[1]), reverse=True)
    if len(candidatos) < 5:
        raise RuntimeError(f"La caché no tiene suficientes configuraciones con {n} instancias.")
    seleccion = candidatos[:k]

    comunes = set.intersection(*(ids for _, ids in seleccion))
    if len(comunes) < n:
        frecuencia = Counter(i for _, ids in seleccion for i in ids)
        comunes = {i for i, _ in frecuencia.most_common(n)}
    instancias = sorted(comunes)[:n]

    R, faltan = [], 0
    for h, _ in seleccion:
        fila = []
        for iid in instancias:
            clave = f"{modelo}|{h}|{iid}|{semilla}"
            if clave in cache:
                fila.append(int(cache[clave][0]))
            else:
                fila.append(0)
                faltan += 1
        R.append(fila)
    if faltan:
        raise RuntimeError(f"La matriz quedó incompleta: faltan {faltan} pares.")
    return R


def correr_5_tamanos(
    ruta_cache: str = "datos/cache_oraculo.json",
    salida_csv: str = "resultados/resultados_5_tamanos.csv",
    salida_png: str | None = "resultados/figura_tiempo_vs_n_reproducida.png",
    repeticiones: int = 10,
    seed: int = 0,
):
    R = matriz_desde_cache(ruta_cache)
    print(f"R real: {len(R)} x {len(R[0])} | unos: {sum(map(sum, R))}")

    filas = []
    for n in N_VALUES:
        R_n = [fila[:n] for fila in R]
        K = len(R_n)
        B = K * n
        algoritmos = (
            ("uniforme", lambda: reparto_uniforme(R_n, B, seed)),
            ("ucb1", lambda: ucb1(R_n, B, seed)),
            ("sucesiva", lambda: sucesiva(R_n, seed)),
        )
        for nombre, fn in algoritmos:
            tiempos = []
            for _ in range(repeticiones):
                t0 = time.perf_counter()
                res = fn()
                tiempos.append((time.perf_counter() - t0) * 1000.0)
            filas.append({
                "n": n,
                "B": B,
                "algoritmo": nombre,
                "tiempo_ms": round(statistics.median(tiempos), 4),
                "precision": res.precision_real,
                "consultas": res.consultas,
            })

    os.makedirs(os.path.dirname(salida_csv) or ".", exist_ok=True)
    with open(salida_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    print(f"{'n':>3} {'B':>4} {'algoritmo':>10} {'tiempo_ms':>10} {'precision':>9} {'consultas':>9}")
    for f_ in filas:
        print(f"{f_['n']:3d} {f_['B']:4d} {f_['algoritmo']:>10} {f_['tiempo_ms']:10.3f} "
              f"{f_['precision']:8.1%} {f_['consultas']:9d}")

    if salida_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        for alg in ("uniforme", "ucb1", "sucesiva"):
            xs = [f_["n"] for f_ in filas if f_["algoritmo"] == alg]
            ys = [f_["tiempo_ms"] for f_ in filas if f_["algoritmo"] == alg]
            plt.plot(xs, ys, marker="o", label=alg)
        plt.xlabel("n (instancias)")
        plt.ylabel("tiempo de CPU (ms)")
        plt.title("Tiempo contra n · matriz real de 10 instancias")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(salida_png, dpi=150)
        print(f"Guardado: {salida_csv} y {salida_png}")
    return filas


if __name__ == "__main__":
    correr_5_tamanos(sys.argv[1] if len(sys.argv) > 1 else "datos/cache_oraculo.json")

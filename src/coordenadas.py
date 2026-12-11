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
    regla: int | None = None,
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
    regla:
        None = búsqueda por coordenadas original (segunda entrega).
        1 = al terminar cada pasada, prueba un índice nuevo en CUALQUIER
            ranura y acepta el cambio si la precisión sube.
        2 = en cada ranura guarda los DOS mejores índices y sigue los dos
            caminos (haz de ancho 2); devuelve el de mayor precisión.
        3 = parte las ranuras en dos grupos, busca en cada grupo con el otro
            fijo y devuelve la mejor de las dos.
    """
    if regla not in (None, 1, 2, 3):
        raise ValueError("regla debe ser None, 1, 2 o 3")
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
    finalistas_regla: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Reglas de la sustentación (si regla es None se salta este bloque y
    # corre la búsqueda original, sin ningún cambio).
    # ------------------------------------------------------------------
    def agotado() -> bool:
        return max_evaluaciones is not None and len(registro) >= max_evaluaciones

    vistos_screen: dict[tuple[int, ...], float] = {}

    def screen(cfg: dict[str, Any]) -> float | None:
        """Precisión en screening; no repite una configuración ya medida."""
        clave = tuple(cfg[x] for x in RANURAS)
        if clave in vistos_screen:
            return vistos_screen[clave]
        if agotado():
            return None
        rr = _evaluar(oraculo, cfg, instancias, registro)
        historial.append(rr.precision)
        vistos_screen[clave] = rr.precision
        return rr.precision

    def pasada_coord(actual, prec_actual, ranuras, pasada):
        """Una pasada: cada ranura del turno prueba sus opciones, las demás fijas."""
        mejoro = False
        for ranura in ranuras:
            base = actual[ranura]
            mejor_opcion, mejor_prec = base, prec_actual
            for opcion in OPCIONES:
                if opcion == base:
                    continue
                candidato = dict(actual)
                candidato[ranura] = opcion
                p = screen(candidato)
                if p is None:
                    break
                if p > mejor_prec:
                    mejor_opcion, mejor_prec = opcion, p
            if mejor_opcion != base:
                actual = dict(actual)
                actual[ranura] = mejor_opcion
                prec_actual = mejor_prec
                mejoro = True
                if verbose:
                    print(f"  pasada {pasada}  {ranura} -> {mejor_opcion}  {mejor_prec:.1%}")
            if agotado():
                break
        return actual, prec_actual, mejoro

    if regla is not None:
        if verbose:
            print(f"=== Regla {regla} ===")
        for numero, inicio_cfg in enumerate(inicios, start=1):
            if agotado():
                break
            actual = dict(inicio_cfg)
            actual["temperatura"] = 0.0
            p0 = screen(actual)
            if verbose:
                print(f"Reinicio {numero}/{reinicios}  inicio {tuple(actual[x] for x in RANURAS)} -> {p0:.1%}")

            if regla == 1:
                prec = p0
                for pasada in range(1, max_pasadas + 1):
                    actual, prec, mejoro = pasada_coord(actual, prec, RANURAS, pasada)
                    # Regla 1: al terminar la pasada, un índice nuevo en cualquier ranura.
                    hubo_cambio = True
                    while hubo_cambio and not agotado():
                        hubo_cambio = False
                        for ranura in RANURAS:
                            for opcion in OPCIONES:
                                if opcion == actual[ranura]:
                                    continue
                                candidato = dict(actual)
                                candidato[ranura] = opcion
                                p = screen(candidato)
                                if p is None:
                                    break
                                if p > prec:
                                    actual, prec = candidato, p
                                    hubo_cambio = mejoro = True
                                    if verbose:
                                        print(f"  regla 1: {ranura} -> {opcion}  {p:.1%}")
                                    break
                            if hubo_cambio or agotado():
                                break
                    if not mejoro or agotado():
                        break
                resultado_local = (prec, dict(actual))

            elif regla == 2:
                # Regla 2: haz de ancho 2. Cada camino se abre en sus dos mejores
                # índices y se conservan los dos mejores caminos.
                caminos = [(p0, dict(actual))]
                for pasada in range(1, max_pasadas + 1):
                    mejor_antes = caminos[0][0]
                    for ranura in RANURAS:
                        nuevos: dict[tuple[int, ...], tuple[float, dict[str, Any]]] = {}
                        for prec_camino, cfg in caminos:
                            opciones = []
                            for opcion in OPCIONES:
                                candidato = dict(cfg)
                                candidato[ranura] = opcion
                                p = prec_camino if opcion == cfg[ranura] else screen(candidato)
                                if p is not None:
                                    # en empate se prefiere conservar el índice actual
                                    opciones.append((p, opcion != cfg[ranura], opcion, candidato))
                            opciones.sort(key=lambda t: (-t[0], t[1], t[2]))
                            for p, _, _, candidato in opciones[:2]:
                                nuevos[tuple(candidato[x] for x in RANURAS)] = (p, candidato)
                        caminos = sorted(nuevos.values(), key=lambda t: -t[0])[:2]
                        if verbose:
                            print(f"  pasada {pasada}  {ranura}: caminos "
                                  + ", ".join(f"{tuple(c[x] for x in RANURAS)} {p:.1%}" for p, c in caminos))
                        if agotado():
                            break
                    if caminos[0][0] <= mejor_antes or agotado():
                        break
                resultado_local = caminos[0]

            else:
                # Regla 3: dos grupos de ranuras; se busca en cada uno con el otro fijo.
                grupos = (("rol", "estrategia", "formato"), ("estilo", "cierre"))
                resultados_grupo = []
                for g, grupo in enumerate(grupos, start=1):
                    cfg, prec = dict(actual), p0
                    for pasada in range(1, max_pasadas + 1):
                        if verbose:
                            print(f"  grupo {g} {grupo}")
                        cfg, prec, mejoro = pasada_coord(cfg, prec, grupo, pasada)
                        if not mejoro or agotado():
                            break
                    resultados_grupo.append((prec, cfg))
                    finalistas_regla.append(cfg)
                resultado_local = max(resultados_grupo, key=lambda t: t[0])

            if mejor_global is None or resultado_local[0] > mejor_global[0]:
                mejor_global = resultado_local

    for numero, inicio_cfg in enumerate(inicios if regla is None else [], start=1):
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
    if regla == 3:
        # Regla 3: los finalistas son los mejores de cada grupo.
        top = []
        for cfg in finalistas_regla:
            clave = tuple(cfg[x] for x in RANURAS)
            if clave not in [t for t, _ in top]:
                top.append((clave, 0.0))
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

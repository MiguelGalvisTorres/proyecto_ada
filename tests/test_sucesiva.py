"""Pruebas de las reglas con recompensas sintéticas; no son resultados del LLM."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from src.bandidos import ResultadoBandido, sucesiva
from src.cache_oraculo import clave_cache


RANURAS = ("rol", "estrategia", "formato", "estilo", "cierre")
BUSQUEDA = [{"id": i, "split": "busqueda"} for i in range(100)]
MANIFIESTO = json.loads(
    (Path(__file__).resolve().parents[1] / "datos/experimento_grupal_galvis.json")
    .read_text(encoding="utf-8")
)


def config(*indices):
    return dict(zip(RANURAS, indices), temperatura=0.0)


class OraculoControlado:
    """Cuenta aciertos conocidos y simula únicamente la reutilización de caché."""

    def __init__(self, aciertos):
        self.aciertos = aciertos
        self.nombre_modelo = "oraculo-controlado-de-pruebas"
        self.cache = {}
        self.llamadas = []

    def evaluar(self, cfg, instancias, semilla=1, *, desc=""):
        indices = tuple(cfg[r] for r in RANURAS)
        self.llamadas.append((indices, len(instancias), semilla))
        limite = self.aciertos(indices)
        claves = [clave_cache(self.nombre_modelo, cfg, x, semilla) for x in instancias]
        for clave, instancia in zip(claves, instancias):
            self.cache.setdefault(clave, [int(instancia["id"] < limite), None, ""])
        return SimpleNamespace(
            precision=sum(self.cache[c][0] for c in claves) / len(claves),
            n=len(claves),
        )


class TestSucesiva(unittest.TestCase):
    def test_interfaz_original_y_consultas_en_cinco_tamanos(self):
        for n, consultas in [(2, 54), (4, 68), (6, 72), (8, 76), (10, 76)]:
            with self.subTest(n=n):
                r = sucesiva([[0] * n for _ in range(20)])
                self.assertIsInstance(r, ResultadoBandido)
                self.assertEqual(r.arm, 0)
                self.assertEqual(r.precision_real, 0.0)
                self.assertEqual(r.consultas, consultas)
                self.assertEqual(sum(r.conteos), consultas)

    def test_original_conserva_candidata_dominante_y_desempata_por_indice(self):
        R = [[0] * 10, [0] * 10, [1] * 10, [1] * 10, [0] * 10]
        r = sucesiva(R, seed=37)
        self.assertEqual(r.arm, 2)
        self.assertEqual(r.precision_real, 1.0)

    def test_regla1_repite_mejoras_y_certifica_vecindario_final(self):
        valores = {
            (0, 0, 0, 0, 0): 5,
            (1, 0, 0, 0, 0): 15,
            (1, 2, 0, 0, 0): 30,
            (3, 2, 0, 0, 0): 45,
            (4, 2, 0, 0, 0): 45,  # El empate no constituye una mejora.
        }
        o = OraculoControlado(lambda c: valores.get(c, 0))
        configs = [config(*indices) for indices in valores]
        antes = copy.deepcopy(configs)
        r = sucesiva(
            [[1] * 10] + [[0] * 10 for _ in configs[1:]], regla=1, configs=configs,
            oraculo=o, busqueda=BUSQUEDA,
        )
        self.assertEqual(configs, antes)
        self.assertEqual(r["config"], config(3, 2, 0, 0, 0))
        self.assertEqual(r["precision_100"], 0.45)
        self.assertEqual([p["precision_100"] for p in r["mejoras"]], [0.05, 0.15, 0.30, 0.45])
        for anterior, siguiente in zip(r["mejoras"], r["mejoras"][1:]):
            self.assertEqual(sum(anterior["config"][s] != siguiente["config"][s] for s in RANURAS), 1)
        vistos = {c for c, _, _ in o.llamadas}
        for vecino in valores:
            if sum(a != b for a, b in zip(vecino, (3, 2, 0, 0, 0))) == 1:
                self.assertIn(vecino, vistos)
                self.assertLessEqual(valores[vecino], 45)
        self.assertTrue(vistos <= set(valores))
        self.assertEqual(len(vistos), len(o.llamadas))
        self.assertTrue(all(n == 100 and seed == 1 for _, n, seed in o.llamadas))
        self.assertEqual(r["consultas_nuevas"], 100 * len(vistos))

    def test_regla1_termina_en_meseta_y_reutiliza_respuestas_al_reanudar(self):
        o = OraculoControlado(lambda c: 0)
        configs = MANIFIESTO["configuraciones"]
        args = dict(regla=1, configs=configs, oraculo=o, busqueda=BUSQUEDA)
        primera = sucesiva([[0] * 10 for _ in configs], **args)
        segunda = sucesiva([[0] * 10 for _ in configs], **args)
        self.assertEqual(len(primera["mejoras"]), 1)
        self.assertEqual(len(primera["evaluaciones_100"]), 15)
        self.assertEqual(primera["consultas_nuevas"], 1500)
        self.assertEqual(segunda["consultas_nuevas"], 0)
        self.assertEqual(primera["config"], segunda["config"])

    def test_regla1_acepta_la_primera_mejora_sin_barrer_vecinas_restantes(self):
        configs = [config(0, 0, 0, 0, 0), config(1, 0, 0, 0, 0),
                   config(2, 0, 0, 0, 0), config(0, 1, 0, 0, 0)]
        valores = {(0, 0, 0, 0, 0): 5, (1, 0, 0, 0, 0): 10,
                   (2, 0, 0, 0, 0): 20, (0, 1, 0, 0, 0): 99}
        o = OraculoControlado(lambda c: valores[c])
        r = sucesiva([[1] * 10] + [[0] * 10] * 3, regla=1, configs=configs,
                     oraculo=o, busqueda=BUSQUEDA)
        self.assertEqual([x["precision_100"] for x in r["mejoras"]], [0.05, 0.10, 0.20])
        self.assertEqual(r["config"], configs[2])
        self.assertEqual([x[0] for x in o.llamadas], list(valores)[:3])
        self.assertLessEqual(r["configuraciones_evaluadas_100"], len(configs))
        self.assertEqual(r["politica_regla1"], "primera_mejora_en_subespacio")

    def test_regla2_lee_ambos_finalistas_de_cache_sin_llamar_al_oraculo(self):
        configs = MANIFIESTO["configuraciones"]
        o = OraculoControlado(lambda c: 9 if c[0] == 1 else 8)
        for cfg in configs[:2]:
            o.evaluar(cfg, BUSQUEDA)
        o.llamadas.clear()
        r = sucesiva([[0] * 10 for _ in configs], regla=2, configs=configs,
                     oraculo=o, busqueda=BUSQUEDA)
        self.assertEqual(r["config"], configs[1])
        self.assertEqual(r["precision_100"], 0.09)
        self.assertEqual(r["consultas_nuevas"], 0)
        self.assertEqual(o.llamadas, [])

    def test_regla3_reutiliza_cache_completa_y_genera_solo_90_pares_faltantes(self):
        configs = MANIFIESTO["configuraciones"]
        o = OraculoControlado(lambda c: 20 if c == (0, 3, 0, 0, 0) else 8)
        o.evaluar(configs[0], BUSQUEDA)
        o.evaluar(configs[10], BUSQUEDA[:10])
        o.llamadas.clear()
        r = sucesiva([[0] * 10 for _ in configs], regla=3, configs=configs,
                     oraculo=o, busqueda=BUSQUEDA)
        self.assertEqual(r["config"], configs[10])
        self.assertEqual(r["consultas_nuevas"], 90)
        self.assertEqual(o.llamadas, [((0, 3, 0, 0, 0), 100, 1)])

    def test_regla2_compara_los_dos_finalistas_sobre_100(self):
        for K in (2, 4, 5, 20):
            with self.subTest(K=K):
                configs = MANIFIESTO["configuraciones"][:K]
                o = OraculoControlado(lambda c: 40 if c[0] == 1 else 10)
                r = sucesiva(
                    [[0] * 10 for _ in range(K)], regla=2,
                    configs=configs, oraculo=o, busqueda=BUSQUEDA,
                )
                self.assertEqual({f["arm"] for f in r["finalistas"]}, {0, 1})
                self.assertEqual(r["config"], configs[1])
                self.assertEqual(r["aciertos"], 40)
                self.assertEqual(len(o.llamadas), 2)
                self.assertEqual(len(r["rondas"][-1]["conservados"]), 2)

    def test_regla3_elimina_en_listas_disjuntas_y_compara_ganadoras(self):
        configs = MANIFIESTO["configuraciones"]
        o = OraculoControlado(lambda c: 30 if c == (0, 3, 0, 0, 0) else 10)
        r = sucesiva(
            [[0] * 10 for _ in range(20)], regla=3,
            configs=configs, oraculo=o, busqueda=BUSQUEDA,
        )
        self.assertEqual([f["arm"] for f in r["finalistas"]], [0, 10])
        self.assertEqual(r["config"], configs[10])
        self.assertEqual(r["precision_100"], 0.3)
        self.assertEqual(r["consultas_eliminacion"], 56)
        rondas1 = [x for x in r["rondas"] if x["grupo"] == 1]
        rondas2 = [x for x in r["rondas"] if x["grupo"] == 2]
        self.assertEqual(rondas1[0]["activos"], list(range(10)))
        self.assertEqual(rondas2[0]["activos"], list(range(10, 20)))
        self.assertEqual([x["columnas"] for x in rondas1], [x["columnas"] for x in rondas2])
        self.assertTrue(all(set(x["activos"]) <= set(range(10)) for x in rondas1))
        self.assertTrue(all(set(x["activos"]) <= set(range(10, 20)) for x in rondas2))
        self.assertEqual(len(o.llamadas), 2)

    def test_empates_finales_conservan_el_menor_indice_original(self):
        configs = MANIFIESTO["configuraciones"]
        for regla in (2, 3):
            with self.subTest(regla=regla):
                r = sucesiva(
                    [[0] * 10 for _ in configs], regla=regla,
                    configs=configs, oraculo=OraculoControlado(lambda c: 10),
                    busqueda=BUSQUEDA,
                )
                self.assertEqual(r["config"], configs[0])

    def test_rechaza_evaluaciones_finales_parciales_o_de_otro_split(self):
        args = dict(regla=1, configs=[config(0, 0, 0, 0, 0)], oraculo=OraculoControlado(lambda c: 0))
        for instancias in (
            BUSQUEDA[:10],
            [dict(x, split="validacion") for x in BUSQUEDA],
            [BUSQUEDA[0]] * 100,
        ):
            with self.subTest(instancias=len(instancias)):
                with self.assertRaises(ValueError):
                    sucesiva([[0] * 10], busqueda=instancias, **args)

    def test_una_respuesta_incompleta_del_oraculo_no_produce_salida_final(self):
        o = SimpleNamespace(evaluar=lambda *a, **kw: SimpleNamespace(n=10, precision=0.1))
        with self.assertRaises(ValueError):
            sucesiva([[0] * 10], regla=1, configs=[config(0, 0, 0, 0, 0)], oraculo=o, busqueda=BUSQUEDA)

    def test_rechaza_parametros_que_impiden_eliminar(self):
        for opciones in ({"eta": 1}, {"n0": 0}, {"regla": 4}):
            with self.subTest(opciones=opciones):
                with self.assertRaises(ValueError):
                    sucesiva([[0], [1]], **opciones)
        with self.assertRaises(ValueError):
            sucesiva([])


if __name__ == "__main__":
    unittest.main()

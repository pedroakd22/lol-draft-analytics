"""La comparación de ligas, con partidos inventados donde la respuesta se sabe."""
import numpy as np
import pandas as pd
import pytest

from conftest import armar_game
from fichas import consultar
from ligas import distintos, fuerza_de_ligas, llamativos, orden, variedad
from test_fichas import LIBRES, preparar


def games_de(liga, n, cambio=None, desde=0):
    """`n` games iguales. `cambio` reemplaza el primer ban."""
    return [armar_game(desde + i, i % 28, [cambio or "L00", *LIBRES[1:]]).assign(liga=liga) for i in range(n)]


def test_presencia_contra_las_otras_ligas():
    con = preparar(games_de("LCK", 30, "X") + games_de("LPL", 60, desde=100) + games_de("LEC", 30, desde=200))
    c = consultar(con, "ligas_campeones")
    x = c.set_index(["liga", "campeon"]).loc[("LCK", "X")]
    assert (x["presente"], x["posibles"], x["esperado"]) == (30, 30, 0)
    assert (x["meses"], x["meses_mas"]) == (1, 1)
    # En LPL, X no sale nunca y en las otras dos sale en 30 de 60: se esperaban 30 de 60
    assert c.set_index(["liga", "campeon"]).loc[("LPL", "X"), "esperado"] == 30
    assert ("LCK", "X") in set(zip(*llamativos(c)[["liga", "campeon"]].to_numpy().T))


def test_la_variedad_no_premia_a_quien_jugo_mas():
    azar = np.random.default_rng(0)
    pocos, muchos = ((azar.random((n, 40)) < 0.25).astype(int) for n in (300, 3000))
    assert distintos(pocos, 5) == pytest.approx(distintos(muchos, 5), rel=0.03)
    assert distintos(np.eye(20, dtype=int), 5) == pytest.approx(5)  # cada game, un campeón nuevo


def test_ligas_iguales_no_muestran_diferencias():
    azar, games = np.random.default_rng(1), []
    for k, liga in enumerate(("LCK", "LPL", "LEC")):
        for i in range(25):
            games.append(armar_game(100 * k + i, i, azar.choice([f"C{j:02}" for j in range(60)], 20, replace=False))
                         .assign(liga=liga))
    _, casualidad = variedad(pd.concat(games, ignore_index=True), mezclas=200)
    assert casualidad > 0.01


def test_orden_por_equipo():
    con = preparar(games_de("LCK", 5) + games_de("LPL", 5, desde=100) + games_de("LEC", 5, desde=200))
    for puesto, valores, casualidad in orden(consultar(con, "ligas_orden"), mezclas=50):
        esperado = 1 if puesto in ("top", "jungla", "mid") else 0
        assert list(valores.values()) == [esperado] * 3 and casualidad == 1


def test_fuerza_mira_contra_quien_gano():
    """A y C ganan 6 de 10 afuera, pero A lo hace contra la liga fuerte y C contra la débil."""
    def cruces(uno, otro, ganados, desde):
        return [armar_game(desde + i, 20, LIBRES, (uno, otro), gano_azul=i < ganados).assign(liga="Worlds")
                for i in range(10)]
    locales = [armar_game(i, 0, LIBRES, (e, e + "2")).assign(liga="L" + e) for i, e in enumerate("ABCD")]
    f = fuerza_de_ligas(pd.concat(locales + cruces("A", "B", 6, 10) + cruces("C", "D", 6, 20)
                                  + cruces("B", "D", 9, 30), ignore_index=True))
    assert list(f) == ["LA", "LB", "LC", "LD"]

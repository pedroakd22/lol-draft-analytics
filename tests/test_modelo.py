"""El modelo no puede hacer trampa: ni mirar el futuro ni proponer lo imposible."""
import numpy as np
import pytest

from calibrar import probabilidades
from conftest import CAMPEONES, DIAS
from features import Constructor, construir
from ganador import Fuerza, construir as construir_ganador, resumir_games

ULTIMO = f"g{2 * (DIAS - 1)}"  # primer game del último día


def columnas_de(df, game_id):
    """Lo que ve el modelo en cada turno de un game."""
    dia = df.loc[df["game_id"] == game_id, "dia"].iloc[0]
    datos = construir(df, dia, dia)
    return {i[2]: x for t in datos.values() for x, i in zip(t["x"], t["info"]) if i[1] == game_id}


def cambiar_campeones(df, filas):
    """Invierte el orden de los campeones en esas filas: son los mismos, en otros turnos."""
    df = df.copy()
    df.loc[filas, "campeon"] = df.loc[filas, "campeon"].to_numpy()[::-1]
    return df


def test_no_mira_los_partidos_que_vienen_despues(partidos):
    """Cambiar otros partidos del mismo día, o posteriores, no cambia lo que ve el modelo."""
    game = f"g{2 * (DIAS - 4)}"
    dia = partidos.loc[partidos["game_id"] == game, "dia"].iloc[0]
    otros = (partidos["dia"] >= dia) & (partidos["game_id"] != game)
    antes, despues = columnas_de(partidos, game), columnas_de(cambiar_campeones(partidos, otros), game)
    assert all(np.array_equal(antes[t], despues[t]) for t in range(1, 21))


def test_si_mira_los_partidos_anteriores(partidos):
    """El control del test anterior: si cambia el pasado, lo que ve el modelo sí cambia."""
    pasado = partidos["game_id"].isin(["g18", "g19", "g20", "g21"])
    antes, despues = columnas_de(partidos, ULTIMO), columnas_de(cambiar_campeones(partidos, pasado), ULTIMO)
    assert not np.array_equal(antes[1], despues[1])


def test_no_mira_los_turnos_que_faltan(partidos):
    """En el turno 10 no se puede saber qué va a salir del 11 en adelante."""
    faltan = (partidos["game_id"] == ULTIMO) & (partidos["turno"] > 10)
    antes, despues = columnas_de(partidos, ULTIMO), columnas_de(cambiar_campeones(partidos, faltan), ULTIMO)
    assert all(np.array_equal(antes[t], despues[t]) for t in range(1, 11))


def test_no_propone_campeones_usados(partidos):
    """Ni los que ya salieron en el draft, ni los bloqueados por la serie."""
    g = partidos[partidos["game_id"] == ULTIMO].copy()
    bloqueados = [c for c in CAMPEONES if c not in set(g["campeon"])][:3]
    g["bloqueados"] = "|".join(bloqueados)
    c = Constructor(CAMPEONES)
    c.avanzar(g["dia"].iloc[0])
    c.preparar_dia()
    elegidos = list(g["campeon"])
    for k, (_, candidatos, _, real) in enumerate(c.turnos(g, [])):
        propuestos = {CAMPEONES[i] for i in candidatos}
        assert propuestos == set(CAMPEONES) - set(bloqueados) - set(elegidos[:k])
        assert CAMPEONES[candidatos[real]] == elegidos[k]


def test_las_chances_suman_100():
    """Y respetan el orden de los puntajes. Con números enormes tampoco falla la cuenta."""
    puntajes = np.array([3.0, -1.0, 0.5, 2.0])
    p = probabilidades(puntajes)
    assert p.sum() == pytest.approx(1)
    assert list(p.argsort()) == list(puntajes.argsort())
    assert probabilidades([900.0, 900.0]) == pytest.approx([0.5, 0.5])


@pytest.fixture
def games(partidos):
    """Los mismos partidos en el formato del modelo de ganador, sin datos de jugadores."""
    return resumir_games(partidos, partidos.iloc[:0].assign(jugador_id=""))


def test_el_ganador_no_se_usa_para_predecirlo(games):
    """Dar vuelta el resultado del último día no cambia los datos con que se lo predice."""
    ultimo = games[-1]["dia"]
    otros = [{**g, "gano": 1 - g["gano"]} if g["dia"] == ultimo else g for g in games]
    a, b = (construir_ganador(x, 48).drop(columns="gano") for x in (games, otros))
    assert a.equals(b)


def test_la_fuerza_sube_al_ganar(games):
    """Lo que gana uno lo pierde el otro, y ganarle a un favorito vale más."""
    f = Fuerza({"modelos": {"equipos": None}, "k": 48})
    game = {**games[0], "gano": 1}
    f.aprender(game)
    assert f.elo["A"] > 1500 > f.elo["B"]
    assert f.elo["A"] + f.elo["B"] == pytest.approx(3000)
    normal = f.elo["A"] - 1500
    f.elo["A"], f.elo["B"] = 1400, 1600
    f.aprender(game)
    assert f.elo["A"] - 1400 > normal

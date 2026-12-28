"""Las consultas SQL de las fichas, con partidos inventados donde la respuesta se sabe."""
import pandas as pd
import pytest

from conftest import armar_game
from fichas import conectar, consultar, llamativos

PUESTOS = ["top", "jungla", "mid", "tirador", "soporte"]
LIBRES = [f"L{i:02}" for i in range(20)]


def preparar(games):
    turnos = pd.concat(games, ignore_index=True)
    picks = turnos[turnos["tipo"] == "pick"].copy()
    picks["jugador_id"] = picks["equipo_id"] + picks.groupby(["game_id", "equipo_id"]).cumcount().astype(str)
    puestos = pd.DataFrame([{"jugador_id": f"{e}{i}", "jugador": f"{e}{i}", "puesto": p}
                            for e in "ABCD" for i, p in enumerate(PUESTOS)])
    return conectar(turnos, picks[["game_id", "equipo_id", "jugador_id", "campeon"]], puestos)


def liga_inventada():
    """A juega 10 games y siempre le banean X. En los 10 de C contra D, X sale una vez."""
    games = []
    for n in range(10):
        # El turno 2 es el primer ban de B, o sea, de los rivales de A
        games.append(armar_game(n, n, ["L00", "X", *LIBRES[2:]], ("A", "B"), gano_azul=n < 7))
        games.append(armar_game(100 + n, n, ["L00", "X" if n == 0 else "L01", *LIBRES[2:]], ("C", "D")))
    return games


def test_balance_y_jugadores():
    con = preparar(liga_inventada())
    b = consultar(con, "balance").set_index("equipo_id")
    assert (b.loc["A", "games"], b.loc["A", "ganados"], b.loc["A", "rojo"]) == (10, 7, 0)
    assert (b.loc["B", "rojo"], b.loc["B", "rojo_ganados"]) == (10, 3)
    j = consultar(con, "jugadores")
    assert (j.loc[j["jugador_id"] == "A0", ["games", "ganados", "total"]] == [10, 7, 10]).all(axis=None)


def test_ban_de_respeto():
    bans = consultar(preparar(liga_inventada()), "bans").set_index(["sentido", "equipo_id", "campeon"])
    x = bans.loc[("recibido", "A", "X")]
    # A los otros se lo banean 1 vez en 19 posibles: 10 de C, 9 de D (un día lo baneó D)
    # y ninguno de B, que siempre lo banea. Para los 10 games de A se espera 10/19.
    assert (x["veces"], x["posibles"]) == (10, 10)
    assert x["esperado"] == pytest.approx(10 / 19)
    assert ("recibido", "A", "X") in llamativos(bans.reset_index()).set_index(
        ["sentido", "equipo_id", "campeon"]).index


def test_no_cuenta_los_campeones_ya_usados_en_la_serie():
    games = liga_inventada()
    games.append(armar_game(50, 5, ["L00", "L01", *LIBRES[2:]], ("A", "B")).assign(bloqueados="X|Y"))
    bans = consultar(preparar(games), "bans").set_index(["sentido", "equipo_id", "campeon"])
    assert bans.loc[("recibido", "A", "X"), "posibles"] == 10


def test_el_primer_dia_del_mes_cae_en_su_mes():
    con = preparar([armar_game(1, 31, LIBRES)])  # 1 de febrero a las 0, hora UTC
    assert con.execute("SELECT DISTINCT month(mes) FROM drafts").fetchall() == [(2,)]


def test_prioridades_y_duplas():
    con = preparar(liga_inventada())
    p = consultar(con, "prioridades").set_index(["equipo_id", "puesto"])["parte"]
    # El jugador A0 usa siempre el primer pick, A1 el segundo, y así
    assert [p["A", r] for r in PUESTOS] == pytest.approx([1, 1, 1, 0, 0])
    d = consultar(con, "duplas")
    assert (d["uno"] < d["otro"]).all() and (d["games"] == 10).all()
    assert d.groupby("equipo_id").size().eq(5).all()

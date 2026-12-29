"""Las columnas de posiciones, con equipos inventados donde la respuesta se sabe."""
import numpy as np
import pandas as pd
import pytest

from conftest import armar_game
from features import COLUMNAS
from jugadores import NUEVAS
from plan import ANCLAS, ROLES
from posiciones import ConPosiciones, puestos_libres

LIBRE = len(COLUMNAS + NUEVAS)  # la primera de las columnas nuevas
TOP, JUNGLA = np.eye(5)[0], np.eye(5)[1]


def test_puestos_libres():
    assert puestos_libres(np.empty((0, 5))) == pytest.approx(np.ones(5))
    assert puestos_libres(np.array([TOP])) == pytest.approx([0, 1, 1, 1, 1])
    # Un flex de top y jungla deja las dos a medias; si después sale un top, era jungla
    flex = (TOP + JUNGLA) / 2
    assert puestos_libres(np.array([flex])) == pytest.approx([0.5, 0.5, 1, 1, 1])
    chicas = 0.96 * np.array([flex, TOP]) + 0.008
    assert puestos_libres(chicas)[:2] == pytest.approx([0, 0], abs=0.1)
    # Con k campeones siempre quedan 5 - k posiciones
    azar = np.random.default_rng(0).dirichlet(np.ones(5), 5)
    for k in range(6):
        assert puestos_libres(azar[:k]).sum() == pytest.approx(5 - k)


def temporada(cambiar_desde=None):
    """120 games. Cada jugador usa siempre campeones de su posición: los de ANCLAS.

    Desde `cambiar_desde` (un número de game), top y jungla intercambian sus campeones.
    """
    azar, games, filas = np.random.default_rng(0), [], []
    for n in range(120):
        por_rol = [azar.permutation(ANCLAS[r])[:4] for r in ROLES]
        picks = [[str(por_rol[r][k]) for r in range(5)] for k in range(2)]
        bans = [str(c) for r in range(5) for c in por_rol[r][2:]]
        g = armar_game(n, n // 2, ["-"] * 20)
        for e, propios in zip("AB", picks):
            g.loc[(g["equipo_id"] == e) & (g["tipo"] == "pick"), "campeon"] = propios
            quien = [1, 0, 2, 3, 4] if cambiar_desde is not None and n >= cambiar_desde else range(5)
            filas += [(f"g{n}", e, f"{e}{q}", f"{e}{q}", c) for q, c in zip(quien, propios)]
        g.loc[g["tipo"] == "ban", "campeon"] = bans
        games.append(g)
    tabla = pd.DataFrame(filas, columns=["game_id", "equipo_id", "jugador_id", "jugador", "campeon"])
    return pd.concat(games, ignore_index=True), tabla


def recorrer(df, tabla, numero):
    """Las columnas nuevas de cada turno de un game, aprendiendo solo de los días anteriores."""
    nombres = sorted(df["campeon"].unique())
    dias = df.drop_duplicates("game_id").set_index("game_id")["dia"]
    c = ConPosiciones(nombres, tabla, dias)
    elegido = df[df["game_id"] == f"g{numero}"]
    for dia, g in df.groupby("dia", sort=True):
        c.avanzar(dia)
        if dia == elegido["dia"].iloc[0]:
            c.preparar_dia()
            return c, [(tipo, [nombres[i] for i in cand], x[:, LIBRE:]) for tipo, cand, x, _ in c.turnos(elegido, [])]
        for _, juego in g.groupby("game_id", sort=False):
            c.aprender(juego)


def test_sabe_que_posicion_falta():
    df, tabla = temporada()
    game = df[df["game_id"] == "g118"]
    _, turnos = recorrer(df, tabla, 118)
    # Último pick del draft: a ese equipo le falta una sola posición, la de quien salió
    k = 19
    tipo, cand, x = turnos[k]
    real = game["campeon"].iloc[k]
    propia = next(r for r in ROLES if real in ANCLAS[r])
    libre = dict(zip(cand, x[:, 0]))
    otras = [v for c, v in libre.items() if c not in ANCLAS[propia]]
    assert tipo == "pick" and x.shape[1] == 2
    assert libre[real] > 0.8 and max(otras) < 0.2


def test_en_el_primer_turno_estan_todas_libres():
    df, tabla = temporada()
    _, turnos = recorrer(df, tabla, 118)
    assert turnos[0][2][:, 0] == pytest.approx(np.ones(len(turnos[0][1])), abs=1e-5)


def test_las_posiciones_no_miran_el_futuro():
    """Si los puestos cambian después de ese mes, las columnas quedan iguales; si cambian antes, no."""
    df, tabla = temporada()
    _, normal = recorrer(df, tabla, 80)
    _, despues = recorrer(df, temporada(cambiar_desde=80)[1], 80)
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(normal, despues))
    desordenada = tabla.copy()
    antes = desordenada["game_id"].isin([f"g{n}" for n in range(60)])
    desordenada.loc[antes, "campeon"] = desordenada.loc[antes, "campeon"].sample(frac=1, random_state=0).to_numpy()
    _, otra = recorrer(df, desordenada, 80)
    assert not all(np.array_equal(a[2], b[2]) for a, b in zip(normal, otra))

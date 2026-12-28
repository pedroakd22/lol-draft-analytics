"""La repetición muestra lo que el modelo esperaba ese día, no lo que se supo después."""
import numpy as np
import pandas as pd
import pytest

from conftest import DIAS
from features import COLUMNAS
from repeticion import dobles, repetir

DESDE = pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=DIAS - 4)


class Popular:
    """Hace de modelo: prefiere a los campeones más elegidos hasta ese día."""

    def decision_function(self, x):
        return x[:, COLUMNAS.index("pick_largo")] * 5


def correr(df):
    picks = df[df["tipo"] == "pick"]
    tabla = pd.DataFrame({"game_id": picks["game_id"], "equipo_id": picks["equipo_id"], "campeon": picks["campeon"],
                          "jugador_id": picks["equipo_id"] + picks["turno"].astype(str)})
    tabla["jugador"] = "J" + tabla["jugador_id"]
    return repetir(df, {"pick": Popular(), "ban": Popular()}, tabla, DESDE)


@pytest.fixture
def jugados(partidos):
    return partidos.assign(torneo="Prueba", equipo=partidos["equipo_id"])


def test_cuenta_lo_que_paso(jugados):
    games = correr(jugados)
    assert len(games) == 8  # dos por día, solo los últimos 4 días
    real = jugados[jugados["dia"] >= DESDE]
    for g, (_, r) in zip(games, real.groupby("game_id", sort=False)):
        assert [t["campeon"] for t in g["turnos"]] == list(r["campeon"])
        assert [t["lado"] for t in g["turnos"]] == list(r["lado"])
        assert g["ganador"] == r.loc[r["gano"], "lado"].iloc[0]
        for t, equipo, turno in zip(g["turnos"], r["equipo_id"], r["turno"]):
            assert t["jugador"] == (f"J{equipo}{turno}" if t["tipo"] == "pick" else None)


def test_el_lugar_coincide_con_la_lista(jugados):
    """Si está entre los 5 esperados tiene su misma chance, y nunca se espera a uno ya usado."""
    for g in correr(jugados):
        usados = set()
        for t in g["turnos"]:
            lista = dict(t["esperados"])
            assert len(lista) == 5 and not usados & set(lista)
            assert list(lista.values()) == sorted(lista.values(), reverse=True)
            if t["campeon"] in lista:
                assert lista[t["campeon"]] == t["chance"]
            if t["lugar"] <= 5:
                assert t["campeon"] in lista
            usados.add(t["campeon"])


def test_no_usa_partidos_posteriores(jugados):
    """Borrar lo que pasó después de un día no cambia la repetición de ese día."""
    corte = DESDE + pd.Timedelta(days=1)
    recortado = correr(jugados[jugados["dia"] <= corte])
    assert recortado == correr(jugados)[:len(recortado)] and len(recortado) == 4


def test_los_picks_dobles_son_los_del_reglamento(jugados):
    """Turnos 8-9, 10-11 y 18-19: siempre los elige dos veces seguidas el mismo equipo."""
    assert {tuple(i + 1 for i in dobles(g["turnos"])) for g in correr(jugados)} == {(8, 10, 18)}


def test_sin_ganador_no_lo_inventa(jugados):
    sin = jugados.assign(gano=pd.array([pd.NA] * len(jugados), dtype="boolean"))
    assert {g["ganador"] for g in correr(sin)} == {None}
    assert np.isfinite([t["chance"] for g in correr(sin) for t in g["turnos"]]).all()

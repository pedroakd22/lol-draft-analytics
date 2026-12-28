"""Lo que la página le manda al programa puede venir mal: hay que rechazarlo."""
import pandas as pd
import pytest

from conftest import CAMPEONES
from plan import ANCLAS, ROLES, Roles
from servidor import Predictor


@pytest.fixture
def predictor():
    """Solo lo que hace falta para validar: no carga el modelo ni los partidos."""
    p = Predictor.__new__(Predictor)
    p.equipos = [{"id": "A"}, {"id": "B"}]
    p.jugadores = [{"id": str(i)} for i in range(10)]
    p.campeones, p.ligas = CAMPEONES, ["LCK"]
    return p


def pedido(**cambios):
    return {"azul": "A", "rojo": "B", "abre": "blue", "liga": "LCK", "fearless": True,
            "titulares_azul": list("01234"), "titulares_rojo": list("56789"),
            "campeones": ["C00", "C01"], "previos": [], "puestos": {}, **cambios}


def test_acepta_un_draft_correcto(predictor):
    predictor._validar(pedido())


@pytest.mark.parametrize("cambio", [
    {"campeones": ["C00", "C00"]},
    {"campeones": ["No existe"]},
    {"campeones": CAMPEONES[:20]},
    {"rojo": "A"},
    {"titulares_rojo": list("06789")},
    {"previos": [pedido(campeones=CAMPEONES[:5])]},
    {"previos": [pedido(campeones=CAMPEONES[:20], ganador="C")]},
], ids=["campeon repetido", "campeon inventado", "draft ya completo", "mismo equipo",
        "jugador en los dos equipos", "game anterior incompleto", "ganador de otro partido"])
def test_rechaza_un_draft_imposible(predictor, cambio):
    with pytest.raises(ValueError):
        predictor._validar(pedido(**cambio))


def test_cada_campeon_va_a_su_posicion():
    """Y si la persona corrige una, se respeta y los demás se acomodan."""
    filas = [(f"g{k}", "A", f"jugador {r}", ANCLAS[r][k]) for k in range(5) for r in ROLES]
    roles = Roles(pd.DataFrame(filas, columns=["game_id", "equipo_id", "jugador_id", "campeon"]))
    picks = [ANCLAS[r][0] for r in reversed(ROLES)]
    assert roles.repartir(picks)[0] == ROLES[::-1]
    corregidos = roles.repartir(picks, {picks[0]: "top", picks[4]: "soporte"})[0]
    assert corregidos == ["top", "tirador", "mid", "jungla", "soporte"]

"""Los datos mal registrados tienen que quedar afuera, y los parches leerse bien."""
import pandas as pd
import pytest

from parches import leer, numero, signo
from probar_draft import ORDEN_EQUIPOS, ORDEN_TIPOS
from tabla import completar_parche, filas_de_serie


def game_crudo(numero, desde=0):
    """Un game como lo entrega la API. Usa 20 campeones a partir del número `desde`."""
    equipos = [{"id": e, "name": e, "side": lado, "won": e == "A", "players": []}
               for e, lado in (("A", "blue"), ("B", "red"))]
    acciones = []
    for k, (e, tipo) in enumerate(zip(ORDEN_EQUIPOS, ORDEN_TIPOS)):
        campeon = f"C{desde + k:02}"
        acciones.append({"sequenceNumber": str(k + 1), "type": tipo, "drafter": {"id": "AB"[e - 1]},
                         "draftable": {"id": campeon, "name": campeon}})
        if tipo == "pick":
            equipos[e - 1]["players"].append({"character": {"name": campeon}})
    return {"id": f"g{numero}", "sequenceNumber": numero, "finished": True, "teams": equipos,
            "draftActions": acciones, "titleVersion": {"name": "16.1"}}


def procesar(games, fecha="2026-01-10T00:00:00Z"):
    return filas_de_serie({"id": "s1", "games": games},
                          {"startTimeScheduled": fecha, "tournament": {"name": "LCK - Spring"}})


def test_un_draft_correcto_entra():
    filas, descartados = procesar([game_crudo(1)])
    assert len(filas) == 20 and not descartados


@pytest.mark.parametrize("romper, motivo", [
    (lambda a: a.pop(), "20 acciones"),
    (lambda a: a[0].update(type="pick"), "orden de ban/pick correcto"),
    (lambda a: a[1].update(drafter={"id": "A"}), "turnos de equipo correctos"),
    (lambda a: a[6].update(draftable={"id": "X", "name": "X"}), "picks = campeones jugados"),
])
def test_un_draft_mal_registrado_queda_afuera(romper, motivo):
    """Y se anota por qué."""
    g = game_crudo(1)
    romper(g["draftActions"])
    filas, descartados = procesar([g])
    assert not filas
    assert motivo in descartados[0]["controles_fallidos"]


def test_fearless_bloquea_lo_ya_jugado():
    """Desde 2025, los picks de un game no se repiten en la serie. Los bans, sí."""
    games = [game_crudo(1), game_crudo(2, desde=20)]
    filas, _ = procesar(games)
    jugados = {f["campeon"] for f in filas if f["game"] == 1 and f["tipo"] == "pick"}
    assert {f["bloqueados"] for f in filas if f["game"] == 1} == {""}
    assert {f["bloqueados"] for f in filas if f["game"] == 2} == {"|".join(sorted(jugados))}
    viejas, _ = procesar(games, fecha="2024-05-10T00:00:00Z")
    assert {f["bloqueados"] for f in viejas} == {""}


def test_el_parche_se_completa_solo_sin_dudas():
    """Entre dos games del 16.1 es 16.1; entre 16.1 y 16.2 no se puede saber."""
    df = pd.DataFrame({"torneo": "LCK", "parche": ["16.1", None, "16.1", None, "16.2"]})
    parches = completar_parche(df)["parche"]
    assert parches[1] == "16.1"
    assert pd.isna(parches[3])


def test_lee_si_un_cambio_es_a_favor_o_en_contra():
    assert signo("Damage", "80", "90") == 1
    assert signo("Cooldown", "10 seconds", "12 seconds") == -1  # esperar más es peor
    assert signo("Damage", "80", "80") == 0
    assert numero("16.10") > numero("16.9")
    html = ('<h2 id="patch-champions">Champions</h2><h3>Ahri</h3><h4>Q</h4>'
            "<li>Damage: 80 ⇒ 90</li><li>Cooldown: 7 ⇒ 9</li><h2>Items</h2>")
    assert [x[:4] for x in leer(html)] == [("Ahri", "ajuste", 1, 1)]

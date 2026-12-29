"""El resumen del año, con partidos inventados donde la respuesta se sabe."""
import numpy as np
import pandas as pd

from anio import consultar_fearless, esperados, lado_o_apertura, presencia, reaccion, resumir, variedad_por_game
from conftest import armar_game
from test_fichas import LIBRES, preparar

PICKS = [i for i, t in enumerate(armar_game(0, 0, LIBRES)["tipo"]) if t == "pick"]
DE_A = [i for i in PICKS if armar_game(0, 0, LIBRES)["equipo_id"][i] == "A"]


def con_picks(numero, cambios, dia=0):
    """Un game normal, con otros campeones en algunos picks del equipo A (0 a 4)."""
    campeones = list(LIBRES)
    for k, c in cambios.items():
        campeones[DE_A[k]] = c
    return armar_game(numero, dia, campeones)


def test_flex_raros_y_de_autor():
    games = [con_picks(i, {0: "Flex"}) for i in range(12)]              # 12 veces en top
    games += [con_picks(20 + i, {2: "Flex"}) for i in range(11)]        # 11 en mid: es flex
    games += [con_picks(40 + i, {0: "Fijo"}) for i in range(60)]
    games += [con_picks(110 + i, {1: "Fijo"}) for i in range(9)]        # 9 de 69: no alcanza
    games += [con_picks(130, {4: "Raro"}, dia=3)]
    r = resumir(preparar([g.assign(torneo="T", equipo=g["equipo_id"], rival=g["rival_id"]) for g in games]))
    assert [(f["campeon"], f["games"], f["equipos"]) for f in r["flex"]] == [("Flex", 23, 1)]
    assert [p[:2] for p in r["flex"][0]["puestos"]] == [["top", 12], ["mid", 11]]
    raro, = r["raros"]
    assert (raro["campeon"], raro["jugador"], raro["veces"], raro["dia"]) == ("Raro", "A4", 1, "04/01/2026")
    # Flex lo juegan A0 y A2, que reúnen cada uno más del 30 %
    assert {(a["campeon"], a["jugador"], a["games"]) for a in r["autor"]} >= {("Flex", "A0", 12), ("Flex", "A2", 11)}
    assert "Raro" not in {a["campeon"] for a in r["autor"]}


def series(anio, fearless, n=20):
    """Series de 3 games con pocos campeones de moda. Con fearless, los usados no vuelven."""
    azar, salida, todos = np.random.default_rng(anio), [], np.array([f"C{i:02}" for i in range(80)])
    moda = np.r_[np.full(12, 20.0), np.ones(68)]
    for liga in ("LCK", "LEC"):
        for s in range(n):
            libres = np.ones(80, bool)
            for game in (1, 2, 3):
                p = moda * libres
                elegidos = azar.choice(80, 20, replace=False, p=p / p.sum())
                g = armar_game(0, 0, todos[elegidos])
                salida.append(g.assign(series_id=f"{anio}{liga}{s}", game_id=f"{anio}{liga}{s}-{game}", game=game,
                                       liga=liga, dia=pd.Timestamp(f"{anio}-03-01", tz="UTC")))
                if fearless:
                    libres[elegidos[PICKS]] = False
    return salida


def test_fearless_abre_la_variedad_del_tercer_game():
    games = series(2024, False) + series(2025, True)
    corta = armar_game(999, 0, LIBRES).assign(series_id="corta")  # llegó a un solo game: no entra
    picks = consultar_fearless(pd.concat([*games, corta], ignore_index=True))
    assert "corta" not in set(picks["series_id"]) and len(picks) == 2 * 40 * 3 * 10
    v = variedad_por_game(picks, mezclas=100)
    assert v[2025]["games"][2] > v[2025]["games"][0] + 5 and v[2025]["azar"] <= 0.02
    assert v[2024]["azar"] > 0.02


def lados_inventados(ventaja_azul, ventaja_abrir, n=6000):
    """Games sueltos con ventajas conocidas. El azul además suele ser el mejor equipo."""
    azar = np.random.default_rng(0)
    abre, esperado = azar.random(n) < 0.4, azar.uniform(0.35, 0.75, n)
    chance = esperado + ventaja_azul + np.where(abre, ventaja_abrir, -ventaja_abrir)
    return pd.DataFrame({"series_id": np.arange(n), "abre": abre, "esperado": esperado,
                         "gano": (azar.random(n) < chance).astype(float)})


def test_separa_el_lado_de_la_apertura():
    r = lado_o_apertura(lados_inventados(0.08, 0), sorteos=300)
    dif = {k: r[k]["gano"] - r[k]["esperado"] for k in ("azul", "abre")}
    assert abs(dif["azul"] - 0.08) < 0.02 and r["azul"]["rango"][0] > 0
    assert r["abre"]["rango"][0] < 0 < r["abre"]["rango"][1]
    r = lado_o_apertura(lados_inventados(0, 0.08), sorteos=300)
    assert r["azul"]["rango"][0] < 0 < r["azul"]["rango"][1] and r["abre"]["rango"][0] > 0.05
    siempre = lados_inventados(0.08, 0).assign(abre=True)  # como hasta 2025: no se puede separar
    assert lado_o_apertura(siempre) is None


def test_lo_esperable_no_mira_el_resultado():
    """Dar vuelta el último game no cambia la chance que tenía antes de jugarse."""
    games = [armar_game(i, i, LIBRES, gano_azul=True) for i in range(5)]
    todos = [pd.concat([*games, armar_game(9, 9, LIBRES, gano_azul=g)]).assign(fecha=lambda t: t["dia"]) for g in (True, False)]
    a, b = (esperados(t) for t in todos)
    assert a["esperado"].tolist() == b["esperado"].tolist() and a["esperado"].is_monotonic_increasing
    assert (a["gano"].iloc[-1], b["gano"].iloc[-1]) == (1, 0)


def test_reaccion_a_los_parches():
    """`Sube` se usa más justo cuando lo mejoran; los demás no cambian. El paso 14.9 a 15.1 no cuenta."""
    azar, games, n = np.random.default_rng(0), [], 0
    for parche, usos, bajos in (("14.8", 18, 18), ("14.9", 42, 0), ("15.1", 60, 0), ("15.2", 60, 0)):
        for k in range(60):
            c = [f"C{i:02}" for i in azar.choice(60, 20, replace=False)]
            c[0] = "Sube" if k < usos else c[0]
            c[1] = "Baja" if k >= 60 - bajos else c[1]
            games.append(armar_game(n, n // 9, c).assign(parche=parche))
            n += 1
    turnos = pd.concat(games, ignore_index=True)
    cambios = pd.DataFrame([("14.8", "C00", "ajuste"), ("14.9", "Sube", "mejora"), ("14.9", "Baja", "empeora"),
                            ("15.1", "Sube", "empeora"), ("15.2", "C01", "ajuste")], columns=["parche", "campeon", "cambio"])
    r = reaccion(turnos, cambios, sorteos=50)
    assert r["parches"] == 2 and r["mejora"]["casos"] == r["empeora"]["casos"] == 1
    assert r["mejora"]["ejemplos"] == [["Sube", "24.9", 0.3, 0.7]]
    assert abs(r["mejora"]["extra"] - 0.4) < 0.1 and abs(r["empeora"]["extra"] + 0.3) < 0.1


def test_la_presencia_no_cuenta_games_bloqueados():
    con, sin = armar_game(0, 0, ["X", *LIBRES[1:]]), armar_game(1, 0, LIBRES).assign(bloqueados="X")
    x, _ = presencia(pd.concat([con, sin]).assign(parche="14.1"))
    assert x.loc["14.1", "X"] == 1

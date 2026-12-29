"""El año en números: flex picks, picks raros, campeones "de autor", qué cambió con
fearless, si ayuda más el lado azul o abrir el draft, y qué pasa cuando Riot toca a un campeón.

Uso: python src/anio.py   arma data/processed/anio.json

Son conteos hechos con las consultas de sql/. No usa los modelos de predicción.
"""
import json
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

from baseline import cargar
from cliente import RAIZ
from fichas import conectar, consultar, puestos
from ganador import ELEGIDA
from jugadores import TABLA
from ligas import MUESTRA, distintos
from parches import TABLA_PARCHES, numero

SALIDA = RAIZ / "data" / "processed" / "anio.json"
MEZCLAS = 500
SORTEOS = 2000
GAMES_PARCHE = 60   # games para saber cuánto se usa un campeón en un parche
MUCHO = 0.10        # subir o bajar 10 puntos de presencia
TRAMOS = [-0.01, 0, 0.02, 0.05, 0.1, 0.2, 0.4, 1]  # para comparar campeones igual de usados


def leer_anio():
    """El resumen ya armado, para la página. None si todavía no se corrió."""
    return json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else None


def variedad_por_game(picks, mezclas=MEZCLAS):
    """Campeones distintos cada MUESTRA games en el game 1, 2 y 3 de la serie, para cada año.

    Se cuenta por liga y se promedia. `azar` dice en qué parte de los sorteos, mezclando el
    orden de los games dentro de cada serie, el tercero le saca al primero tanta diferencia.
    """
    sorteo, salida = np.random.default_rng(0), {}
    for anio, del_anio in picks.groupby("anio"):
        ligas = []
        for _, p in del_anio.groupby("liga"):
            tabla = pd.crosstab([p["series_id"], p["game"]], p["campeon"]).clip(upper=1)
            x = tabla.to_numpy().reshape(-1, 3, tabla.shape[1])  # serie, game, campeón
            if len(x) >= MUESTRA:
                ligas.append(x)
        if not ligas:
            continue

        def medir(mezclar):
            partes = []
            for x in ligas:
                orden = np.tile(np.arange(3), (len(x), 1))
                if mezclar:
                    orden = sorteo.permuted(orden, axis=1)
                y = x[np.arange(len(x))[:, None], orden]
                partes.append([distintos(y[:, k]) for k in range(3)])
            return np.mean(partes, axis=0)

        real = medir(False)
        sueltos = np.array([medir(True) for _ in range(mezclas)])
        dif = np.abs(sueltos[:, 2] - sueltos[:, 0])
        salida[int(anio)] = {"series": sum(map(len, ligas)), "games": real.round(1).tolist(),
                             "azar": float((dif >= abs(real[2] - real[0])).mean())}
    return salida


def esperados(todo):
    """Un renglón por game: si ganó el azul y qué chance tenía solo por el nivel de los equipos.

    El nivel es el Elo antes de ese game: sube al ganar, y más si el rival era mejor.
    """
    g = todo[(todo["lado"] == "blue") & todo["gano"].notna()].drop_duplicates("game_id")
    elo, filas = defaultdict(lambda: 1500.0), []
    for f in g.sort_values(["fecha", "series_id", "game"]).itertuples():
        chance = 1 / (1 + 10 ** ((elo[f.rival_id] - elo[f.equipo_id]) / 400))
        filas.append((f.series_id, f.dia.year, bool(f.abre), float(f.gano), chance))
        cambio = ELEGIDA["k"] * (float(f.gano) - chance)
        elo[f.equipo_id] += cambio
        elo[f.rival_id] -= cambio
    return pd.DataFrame(filas, columns=["series_id", "anio", "abre", "gano", "esperado"])


def lado_o_apertura(games, sorteos=SORTEOS):
    """Separa la ventaja del lado azul de la de abrir el draft.

    Hasta 2025 el azul abría siempre y no se podían distinguir. Para medir el lado se promedian
    los games en que el azul abrió y en los que no, y para medir la apertura, los dos lados.
    El rango del 95 % sale de resortear series enteras.
    """
    x = pd.DataFrame({(abre, c): games[c].where(games["abre"] == abre, 0) if c != "n" else games["abre"] == abre
                      for abre in (True, False) for c in ("n", "gano", "esperado")}).astype(float)
    if min(x[True, "n"].sum(), x[False, "n"].sum()) == 0:
        return None
    x = x.groupby(games["series_id"]).sum().to_numpy()

    def medir(s):
        """Por cada sorteo: [ganó, esperable] del azul y del que abre."""
        a, b = s[..., 1:3] / s[..., :1], s[..., 4:6] / s[..., 3:4]
        return np.stack([(a + b) / 2, (a + 1 - b) / 2], axis=-2)

    azar = np.random.default_rng(0)
    real = medir(x.sum(0))
    sueltos = np.array([medir(x[azar.integers(0, len(x), len(x))].sum(0)) for _ in range(sorteos)])
    rango = np.percentile(sueltos[..., 0] - sueltos[..., 1], [2.5, 97.5], axis=0)
    return {"games": len(games), **{nombre: {"gano": round(real[i, 0], 4), "esperado": round(real[i, 1], 4),
                                             "rango": rango[:, i].round(4).tolist()}
                                    for i, nombre in enumerate(("azul", "abre"))}}


def presencia(turnos):
    """En qué parte de los games en que estaba disponible apareció cada campeón, por parche."""
    games = turnos.drop_duplicates("game_id")
    n = games.groupby("parche").size()
    b = games[["parche"]].assign(campeon=games["bloqueados"].str.split("|")).explode("campeon")
    sale = pd.crosstab(turnos["parche"], turnos["campeon"])
    usados = pd.crosstab(b["parche"], b["campeon"]).reindex(index=sale.index, columns=sale.columns, fill_value=0)
    return sale / (-usados).add(n, axis=0).where(lambda x: x > 0), n


def reaccion(turnos, cambios, sorteos=SORTEOS):
    """Cuánto cambia la presencia de un campeón en el parche en que Riot lo toca.

    A un campeón lo mejoran porque se usa poco, y podría subir igual. Por eso `extra` descuenta
    lo que cambiaron, en promedio, los campeones igual de usados que Riot no tocó. Solo cuentan
    los pasos de un parche al siguiente, sin los inicios de temporada, que mueven todo a la vez.
    """
    x, n = presencia(turnos[turnos["parche"].notna()])
    publicados = sorted(cambios["parche"].unique(), key=numero)
    tipo = cambios.set_index(["parche", "campeon"])["cambio"]
    pasos = []
    for antes, despues in zip(publicados, publicados[1:]):
        if numero(antes)[0] == numero(despues)[0] and min(n.get(antes, 0), n.get(despues, 0)) >= GAMES_PARCHE:
            t = pd.DataFrame({"antes": x.loc[antes], "despues": x.loc[despues]}).dropna()
            t["cambio"] = tipo.reindex([(despues, c) for c in t.index]).fillna("nada").to_numpy()
            pasos.append(t.rename_axis("campeon").reset_index().assign(parche=despues))
    if not pasos:
        return None
    t = pd.concat(pasos, ignore_index=True)
    t["dif"] = t["despues"] - t["antes"]
    tramo = pd.cut(t["antes"], TRAMOS, labels=False)
    quietos = t["cambio"] == "nada"
    t["extra"] = t["dif"] - tramo.map(t[quietos].groupby(tramo[quietos])["dif"].mean())
    t = t.dropna(subset=["extra"])  # sin campeones parecidos no hay con qué comparar
    azar, salida = np.random.default_rng(0), {"parches": len(pasos)}
    for cambio, sube in (("mejora", True), ("empeora", False), ("nada", True)):
        c = t[t["cambio"] == cambio]
        if c.empty:
            return None
        salida[cambio] = {"casos": len(c), "suben": round(float((c["dif"] > MUCHO).mean()), 3),
                          "bajan": round(float((c["dif"] < -MUCHO).mean()), 3)}
        if cambio == "nada":
            continue
        # Se resortean parches enteros: los campeones de un mismo parche se mueven juntos
        s = c.groupby("parche")["extra"].agg(["sum", "count"]).to_numpy()
        m = s[azar.integers(0, len(s), (sorteos, len(s)))].sum(1)
        ejemplos = c.sort_values("dif", ascending=not sube).head(3)
        salida[cambio] |= {
            "extra": round(float(c["extra"].mean()), 4),
            "rango": np.nanpercentile(m[:, 0] / m[:, 1], [2.5, 97.5]).round(4).tolist(),
            # Riot los llama por el año (26.4) y GRID con la numeración vieja (16.4)
            "ejemplos": [[e.campeon, f"{numero(e.parche)[0] + 10}.{numero(e.parche)[1]}",
                          round(e.antes, 3), round(e.despues, 3)] for e in ejemplos.itertuples()]}
    return salida


def resumir(con):
    """Las tres listas del año, en el formato de la página."""
    flex = []
    for campeon, g in consultar(con, "flex").groupby("campeon", sort=False):
        f = g.iloc[0]
        # Los puestos donde salió una o dos veces no cuentan como costumbre
        usos = [[u.puesto, int(u.games), int(u.ganados)] for u in g.itertuples() if u.games >= 5]
        flex.append({"campeon": campeon, "games": int(f["total"]), "equipos": int(f["equipos"]), "puestos": usos})
    # Primero los más repartidos: los que menos se juegan en su puesto principal
    flex.sort(key=lambda f: f["puestos"][0][1] / f["games"])
    raros = [{"campeon": r.campeon, "veces": int(r.veces), "jugador": r.jugador, "puesto": r.puesto,
              "equipo": r.equipo, "rival": r.rival, "torneo": r.torneo, "dia": r.dia.strftime("%d/%m/%Y"),
              "gano": None if pd.isna(r.gano) else bool(r.gano)} for r in consultar(con, "raros").itertuples()]
    autor = [{"campeon": a.campeon, "jugador": a.jugador, "games": int(a.games), "ganados": int(a.ganados),
              "total": int(a.total)} for a in consultar(con, "autor").itertuples()]
    return {"flex": flex, "raros": raros, "autor": autor}


def consultar_fearless(turnos):
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.register("turnos", turnos)
    return consultar(con, "fearless")


def main():
    todo, tabla = cargar(), pd.read_parquet(TABLA)
    anio = int(todo["dia"].max().year)
    turnos = todo[todo["dia"].dt.year == anio]
    r = {"anio": anio, "muestra": MUESTRA, "games": int(turnos["game_id"].nunique()),
         "hasta": turnos["dia"].max().strftime("%d/%m/%Y"),
         **resumir(conectar(turnos, tabla, puestos(tabla))),
         "fearless": variedad_por_game(consultar_fearless(todo)),
         "lado": lado_o_apertura(esperados(todo).query("anio == @anio")),
         "parches": reaccion(todo, pd.read_parquet(TABLA_PARCHES)) if TABLA_PARCHES.exists() else None}
    SALIDA.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    print("Flex:", ", ".join(f"{f['campeon']} ({' / '.join(f'{p} {n}' for p, n, _ in f['puestos'])})" for f in r["flex"]))
    print("Raros:", ", ".join(f"{x['campeon']} ({x['jugador']})" for x in r["raros"] if x["veces"] == 1))
    for nombre in ("azul", "abre") if r["lado"] else ():
        v = r["lado"][nombre]
        print(f"{nombre}: ganó {100 * v['gano']:.1f} %, esperable {100 * v['esperado']:.1f} %, "
              f"diferencia de {100 * v['rango'][0]:.1f} a {100 * v['rango'][1]:.1f} puntos")
    for nombre in ("mejora", "empeora") if r["parches"] else ():
        v = r["parches"][nombre]
        print(f"{nombre}: {v['casos']} casos, {100 * v['extra']:+.1f} puntos ({100 * v['rango'][0]:.1f} a "
              f"{100 * v['rango'][1]:.1f}), suben {100 * v['suben']:.0f} %, bajan {100 * v['bajan']:.0f} %, {v['ejemplos']}")
    print("De autor:", ", ".join(f"{a['campeon']} de {a['jugador']} ({a['games']} de {a['total']})" for a in r["autor"]))
    for y, f in r["fearless"].items():
        print(f"{y}: {f['series']} series, campeones distintos en el game 1, 2 y 3: {f['games']}, por azar {100 * f['azar']:.1f} %")


if __name__ == "__main__":
    main()

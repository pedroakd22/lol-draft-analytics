"""Repite partidos ya jugados: qué esperaba el modelo en cada turno y qué salió.

Uso:
  python src/repeticion.py tabla    arma data/processed/repeticion.json
  python src/repeticion.py fallas   mide en qué casos acierta menos (docs/ficha_modelo.md)

Solo entran games desde agosto de 2026, porque el modelo se entrenó con los anteriores:
en esos acertaría de más, como quien rinde un examen que ya vio. Y para cada game usa
únicamente lo que pasó en días anteriores, igual que en la prueba del modelo.
"""
import json
import sys
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from baseline import INICIO_TEST, cargar
from calibrar import probabilidades
from cliente import RAIZ
from jugadores import TABLA, ConJugadores

MODELO = RAIZ / "modelos" / "modelo_jugadores.joblib"
SALIDA = RAIZ / "data" / "processed" / "repeticion.json"
PRIMEROS = 5


def repetir(df, modelos, tabla, desde):
    """Un registro por game desde `desde`, con lo que esperaba el modelo en cada turno."""
    memoria = ConJugadores(sorted(df["campeon"].unique()), tabla)
    nombres = np.array(sorted(df["campeon"].unique()))
    quien = {(f.game_id, f.campeon): f.jugador for f in tabla.itertuples()}
    salida = []
    for dia, del_dia in df.groupby("dia", sort=True):
        memoria.avanzar(dia)
        juegos = [g for _, g in del_dia.groupby("game_id", sort=False)]
        if dia >= desde:
            memoria.preparar_dia()
            previos, del_dia = defaultdict(list), []
            for g in juegos:
                serie = previos[g["series_id"].iloc[0]]
                del_dia.append(list(memoria.turnos(g, serie)))
                serie.append(g)
            chances = predecir(modelos, [t for turnos in del_dia for t in turnos])
            for g, turnos in zip(juegos, del_dia):
                salida.append(describir(g, [resumir(nombres, cand, next(chances), real)
                                            for _, cand, _, real in turnos], quien))
        # Recién al terminar el día se aprende de sus games
        for g in juegos:
            memoria.aprender(g)
    return salida


def predecir(modelos, turnos):
    """La chance de cada candidato, turno por turno. Pedirlas todas juntas es mucho más rápido."""
    puntajes = {}
    for tipo, modelo in modelos.items():
        propios = [k for k, t in enumerate(turnos) if t[0] == tipo]
        z = modelo.decision_function(np.concatenate([turnos[k][2] for k in propios]))
        cortes = np.cumsum([len(turnos[k][1]) for k in propios])[:-1]
        puntajes.update(zip(propios, np.split(z, cortes)))
    return (probabilidades(puntajes[k]) for k in range(len(turnos)))


def resumir(nombres, cand, p, real):
    mejores = (-p).argsort(kind="stable")[:PRIMEROS]
    return {"campeon": str(nombres[cand[real]]), "lugar": int((p >= p[real]).sum()),
            "chance": round(float(p[real]), 4),
            "esperados": [[str(nombres[cand[k]]), round(float(p[k]), 4)] for k in mejores]}


def describir(g, turnos, quien):
    f, lados = g.iloc[0], g.drop_duplicates("lado").set_index("lado")
    ganador = [lado for lado, gano in lados["gano"].items() if pd.notna(gano) and gano]
    for t, lado, tipo in zip(turnos, g["lado"], g["tipo"]):
        t["lado"], t["tipo"] = lado, tipo
        t["jugador"] = quien.get((f["game_id"], t["campeon"]))
    return {"serie": f["series_id"], "game": int(f["game"]), "torneo": f["torneo"],
            "dia": f["dia"].strftime("%d/%m/%Y"),
            "equipos": {lado: lados.loc[lado, "equipo"] for lado in ("blue", "red")},
            "ganador": ganador[0] if ganador else None, "turnos": turnos}


def armar_tabla():
    games = repetir(cargar(), joblib.load(MODELO)["modelos"], pd.read_parquet(TABLA), INICIO_TEST)
    SALIDA.write_text(json.dumps(games, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    t = pd.DataFrame([{"tipo": x["tipo"], "cinco": x["lugar"] <= 5}
                      for g in games for x in g["turnos"]])
    print(f"{len(games)} games. Entre los 5: {(t.groupby('tipo')['cinco'].mean() * 100).round(1).to_dict()}")


def dobles(turnos):
    """Primer turno de cada par de picks seguidos de un mismo equipo."""
    return [i for i in range(19) if turnos[i]["tipo"] == turnos[i + 1]["tipo"] == "pick"
            and turnos[i]["lado"] == turnos[i + 1]["lado"]]


def fallas():
    """Top-5 según el turno, la seguridad del modelo y lo conocido que era el campeón."""
    if not SALIDA.exists():
        raise SystemExit("Faltan los partidos: corré antes src/repeticion.py tabla")
    games = json.loads(SALIDA.read_text(encoding="utf-8"))
    t = pd.DataFrame([{**x, "turno": i, "game": g["game"], "liga": g["torneo"].split(" - ")[0],
                       "dia": pd.to_datetime(g["dia"], format="%d/%m/%Y", utc=True),
                       "favorito": x["esperados"][0][1] * 100, "cinco": (x["lugar"] <= 5) * 100}
                      for g in games for i, x in enumerate(g["turnos"], 1)])

    def mostrar(titulo, datos, grupo):
        r = datos.groupby(grupo, observed=True)["cinco"].agg(["mean", "size"]).round(1)
        print(f"\n{titulo}\n{r.rename(columns={'mean': 'top-5', 'size': 'casos'}).to_string()}")

    mostrar("Por turno", t, ["tipo", "turno"])
    mostrar("Por liga", t, ["tipo", "liga"])
    mostrar("Por game de la serie", t, ["tipo", "game"])
    t["seguridad"] = pd.cut(t["favorito"], [0, 20, 30, 50, 100])
    mostrar("Por la chance que le dio a su favorito", t, ["tipo", "seguridad"])

    # Cuánto se conocía a cada campeón elegido, mirando solo días anteriores
    df = cargar()
    dias = {c: d.sort_values() for c, d in df[df["tipo"] == "pick"].groupby("campeon")["dia"]}
    tabla = pd.read_parquet(TABLA).merge(df.drop_duplicates("game_id")[["game_id", "dia"]], on="game_id")
    # Algunos jugadores cambian de nombre: se los sigue por su identificador
    ids = {(d, j): i for d, j, i in zip(tabla["dia"], tabla["jugador"], tabla["jugador_id"])}
    primera = tabla.groupby(["jugador_id", "campeon"])["dia"].min()
    picks = t[t["tipo"] == "pick"].copy()
    picks["usos"] = [dias[c].searchsorted(d) - dias[c].searchsorted(d - pd.Timedelta(days=30))
                     for c, d in zip(picks["campeon"], picks["dia"])]
    picks["usos"] = pd.cut(picks["usos"], [-1, 4, 19, 49, 9999], labels=["0 a 4", "5 a 19", "20 a 49", "50 o más"])
    mostrar("Picks, según cuántas veces se había elegido en los 30 días anteriores", picks, "usos")
    picks["estreno"] = [primera[ids[d, j], c] >= d for j, c, d in zip(picks["jugador"], picks["campeon"], picks["dia"])]
    mostrar("Picks, según si es la primera vez del jugador con ese campeón desde 2024", picks, "estreno")

    pares = [(g["turnos"][i], g["turnos"][i + 1]) for g in games for i in dobles(g["turnos"])]
    primero, segundo, alguno = np.mean([
        (a["lugar"] <= 5, b["lugar"] <= 5, bool({a["campeon"], b["campeon"]} & set(dict(a["esperados"]))))
        for a, b in pares], axis=0) * 100
    print(f"\nDos picks seguidos del mismo equipo ({len(pares)} pares): acierta el primero el {primero:.1f} % "
          f"y el segundo el {segundo:.1f} %.\nEn el {alguno:.1f} %, alguno de los dos estaba en la lista del primero.")


if __name__ == "__main__":
    if sys.argv[1:] not in (["tabla"], ["fallas"]):
        raise SystemExit(__doc__)
    {"tabla": armar_tabla, "fallas": fallas}[sys.argv[1]]()

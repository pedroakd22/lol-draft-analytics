"""Repite partidos ya jugados: qué esperaba el modelo en cada turno y qué salió.

Uso: python src/repeticion.py tabla   arma data/processed/repeticion.json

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


if __name__ == "__main__":
    if sys.argv[1:] != ["tabla"]:
        raise SystemExit(__doc__)
    armar_tabla()

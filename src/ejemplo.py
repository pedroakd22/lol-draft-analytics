"""Muestra, turno por turno, qué predecía el modelo en una serie de la tabla.

Uso: python src/ejemplo.py [id_de_serie] [game]
El modelo se entrenó hasta julio de 2026: usar series posteriores para una prueba justa.
"""
import sys

import joblib

from baseline import cargar
from cliente import RAIZ
from features import Constructor


def main(sid="3012978", numero="1"):
    df = cargar()
    serie = df[df["series_id"] == sid]
    juego = serie[serie["game"] == int(numero)]
    if juego.empty:
        raise SystemExit("Ese game no está en la tabla")
    dia = juego["dia"].iloc[0]
    modelos = joblib.load(RAIZ / "modelos" / "modelo.joblib")["modelos"]

    campeones = sorted(df["campeon"].unique())
    c = Constructor(campeones)
    for d, del_dia in df[df["dia"] < dia].groupby("dia", sort=True):
        c.avanzar(d)
        for _, g in del_dia.groupby("game_id", sort=False):
            c.aprender(g)
    c.avanzar(dia)
    c.preparar_dia()

    previos = [g for _, g in serie[serie["game"] < int(numero)].groupby("game", sort=True)]
    for fila, (tipo, cand, x, real) in zip(juego.itertuples(), c.turnos(juego, previos)):
        p = modelos[tipo].predict_proba(x)[:, 1]
        orden = (-p).argsort()
        lugar = int((p >= p[real]).sum())
        top = ", ".join(campeones[cand[k]] for k in orden[:5])
        print(f"{fila.turno:>2} {tipo:<4} {fila.equipo:<16} {fila.campeon:<13} "
              f"puesto {lugar:>3} {'*' if lugar <= 5 else ' '} | {top}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

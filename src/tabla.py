"""Arma data/processed/draft.parquet: una fila por pick o ban.

Los games con el draft mal registrado quedan afuera y se anotan, con los
controles que fallaron, en data/processed/descartados.csv.
"""
import json

import pandas as pd

from cliente import RAIZ
from probar_draft import revisar

CRUDO = RAIZ / "data" / "raw"
SALIDA = RAIZ / "data" / "processed"

# Desde 2025 se juega "fearless": un campeón jugado no se repite en la serie.
# Se ve en los datos: en 2024 se repetían en casi todas y desde 2025, en casi ninguna.
INICIO_FEARLESS = "2025-01-01"


def campeones_jugados(game):
    return {p["character"]["name"] for t in game["teams"] for p in t["players"]
            if p.get("character")}


def filas_de_serie(serie, info):
    """Devuelve (filas, descartados) de una serie."""
    filas, descartados = [], []
    fecha, torneo = info["startTimeScheduled"], info["tournament"]["name"]
    fearless = fecha >= INICIO_FEARLESS
    usados = set()   # campeones de games anteriores de la serie
    vistos = set()   # drafts ya cargados, para detectar partidas rehechas

    # Un game rehecho puede compartir número: primero va el que no terminó
    for g in sorted(serie["games"], key=lambda g: (g["sequenceNumber"], g["finished"])):
        acciones = sorted(g["draftActions"], key=lambda a: int(a["sequenceNumber"]))
        controles = revisar(g, acciones)
        hay_ganador = controles.pop("un solo ganador")
        controles.pop("tiene parche")
        fallas = [k for k, ok in controles.items() if not ok]

        draft = tuple((a["drafter"]["id"], a["draftable"]["id"]) for a in acciones)
        if not fallas and draft in vistos:
            fallas = ["draft no repetido (partida rehecha)"]

        if fallas:
            descartados.append({
                "series_id": serie["id"], "game_id": g["id"],
                "game": g["sequenceNumber"], "fecha": fecha, "torneo": torneo,
                "controles_fallidos": "; ".join(fallas),
            })
        else:
            vistos.add(draft)
            equipos = {t["id"]: t for t in g["teams"]}
            abre = acciones[0]["drafter"]["id"]
            for a in acciones:
                e = equipos[a["drafter"]["id"]]
                rival = next(t for t in g["teams"] if t["id"] != e["id"])
                filas.append({
                    "series_id": serie["id"], "game_id": g["id"],
                    "game": g["sequenceNumber"], "fecha": fecha,
                    "liga": torneo.split(" - ")[0].split()[0].replace("First", "First Stand"),
                    "torneo": torneo.split(" (")[0],
                    "parche": (g.get("titleVersion") or {}).get("name"),
                    "turno": int(a["sequenceNumber"]), "tipo": a["type"],
                    "equipo_id": e["id"], "equipo": e["name"],
                    "rival_id": rival["id"], "rival": rival["name"],
                    "lado": e["side"], "abre": e["id"] == abre,
                    "campeon": a["draftable"]["name"],
                    "gano": e["won"] if hay_ganador else None,
                    "fearless": fearless,
                    "bloqueados": "|".join(sorted(usados)) if fearless else "",
                })
        # También suma los games descartados: esos campeones quedaron usados igual.
        # Los que no terminaron no cuentan, porque se rehacen.
        if g["finished"] and hay_ganador:
            usados |= campeones_jugados(g)
    return filas, descartados


def completar_parche(df):
    """Completa el parche solo si no hay dudas.

    Dentro de un torneo, si el game anterior y el siguiente con parche conocido
    coinciden, el del medio es el mismo. En cualquier otro caso queda vacío.
    """
    antes = df.groupby("torneo")["parche"].ffill()
    despues = df.groupby("torneo")["parche"].bfill()
    df["parche_estimado"] = df["parche"].isna() & antes.notna() & (antes == despues)
    df["parche"] = df["parche"].where(~df["parche_estimado"], antes)
    return df


def main():
    catalogo = {s["id"]: s for s in
                json.loads((CRUDO / "catalogo.json").read_text(encoding="utf-8"))}
    filas, descartados = [], []
    for archivo in (CRUDO / "series").glob("*.json"):
        serie = json.loads(archivo.read_text(encoding="utf-8"))
        f, d = filas_de_serie(serie, catalogo[serie["id"]])
        filas += f
        descartados += d

    df = pd.DataFrame(filas)
    df["fecha"] = pd.to_datetime(df["fecha"], utc=True)
    df["gano"] = df["gano"].astype("boolean")  # admite vacío, además de sí y no
    df = df.sort_values(["fecha", "series_id", "game", "turno"], ignore_index=True)
    df = completar_parche(df)

    df.to_parquet(SALIDA / "draft.parquet", index=False)
    pd.DataFrame(descartados).sort_values("fecha").to_csv(
        SALIDA / "descartados.csv", index=False, encoding="utf-8-sig")
    print(f"{len(df)} filas, {df['game_id'].nunique()} games, "
          f"{len(descartados)} games descartados")


if __name__ == "__main__":
    main()

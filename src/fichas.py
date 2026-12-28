"""Arma la ficha de cada equipo: jugadores, prioridades, duplas y bans.

Uso:
  python src/fichas.py tabla       arma data/processed/fichas.json con el último año
  python src/fichas.py comprobar   ¿los bans de respeto se repiten, o son casualidad?

Las cuentas están en sql/, una consulta por archivo. Se corren con DuckDB, que usa SQL
directamente sobre los archivos parquet. No usa los modelos de predicción.
"""
import json
import sys
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

from baseline import cargar
from cliente import RAIZ
from jugadores import TABLA
from plan import ROLES, Roles

SQL = RAIZ / "sql"
SALIDA = RAIZ / "data" / "processed" / "fichas.json"
VECES_MAS = 1.5     # un ban llama la atención si pasa 1,5 veces más de lo esperable...
MINIMO = 5          # y tiene que haber pasado al menos 5 veces
SORPRESA = 3        # ...y se aleja 3 desvíos: con pocos games, el azar solo no alcanza
CONOCIDO = 5        # games con un campeón para decir que es de un jugador
PARTE_MINIMA = 0.2  # parte de los games del equipo para figurar en la ficha


def puestos(tabla):
    """La posición de cada jugador, que GRID no informa y se deduce."""
    r = Roles(tabla)
    nombres = tabla.drop_duplicates("jugador_id", keep="last").set_index("jugador_id")["jugador"]
    return pd.DataFrame({"jugador_id": r.jugadores, "jugador": nombres.loc[r.jugadores].to_numpy(),
                         "puesto": [ROLES[k] for k in r.de_jugador.argmax(1)]})


def conectar(turnos, planteles, puestos):
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")  # si no, el día 1 cae en el mes anterior en Argentina
    for nombre, df in (("turnos", turnos), ("planteles", planteles), ("puestos", puestos)):
        con.register(f"{nombre}_df", df)
        con.execute(f"CREATE TABLE {nombre} AS SELECT * FROM {nombre}_df")
    con.execute((SQL / "0_vistas.sql").read_text(encoding="utf-8"))
    return con


def consultar(con, nombre):
    return con.execute((SQL / f"{nombre}.sql").read_text(encoding="utf-8")).df()


def llamativos(bans):
    """Se queda con los bans que no se explican por la moda ni, probablemente, por el azar."""
    sorpresa = (bans["veces"] - bans["esperado"]) / np.sqrt(bans["esperado"].clip(lower=0.5))
    b = bans.assign(sorpresa=sorpresa)
    return (b[(b["veces"] >= MINIMO) & (b["veces"] >= VECES_MAS * b["esperado"]) & (b["sorpresa"] >= SORPRESA)]
            .sort_values("sorpresa", ascending=False))


def leer_fichas():
    """Las fichas ya armadas, para la página. Vacías si todavía no se corrió `tabla`."""
    if not SALIDA.exists():
        return {"anio": None, "equipos": {}}
    return json.loads(SALIDA.read_text(encoding="utf-8"))


def main():
    todo, tabla = cargar(), pd.read_parquet(TABLA)
    anio = todo["dia"].max().year
    turnos = todo[todo["dia"].dt.year == anio]
    lugar = puestos(tabla)
    con = conectar(turnos, tabla, lugar)
    # Con quién se asocia cada ban: el del equipo que más lo jugó, contando años anteriores
    historial = tabla.groupby(["jugador_id", "campeon"]).size()
    fichas = {b.equipo_id: {"balance": {k: int(v) for k, v in b._asdict().items()
                                        if k not in ("Index", "equipo_id")},
                            "jugadores": [], "prioridades": {}, "duplas": [], "respeto": [], "bans": []}
              for b in consultar(con, "balance").itertuples()}

    plantel = defaultdict(list)
    j = consultar(con, "jugadores")
    for (e, i), g in j.groupby(["equipo_id", "jugador_id"], sort=False):
        f = g.iloc[0]
        if f["total"] >= PARTE_MINIMA * fichas[e]["balance"]["games"]:
            plantel[e].append(i)
            fichas[e]["jugadores"].append({
                "nombre": f["jugador"], "puesto": f["puesto"], "games": int(f["total"]),
                "campeones": [[c.campeon, int(c.games), int(c.ganados)] for c in g.itertuples()]})
    for e in fichas:
        fichas[e]["jugadores"].sort(key=lambda x: (ROLES.index(x["puesto"]), -x["games"]))
    for p in consultar(con, "prioridades").itertuples():
        fichas[p.equipo_id]["prioridades"][p.puesto] = [round(p.parte, 3), round(p.parte_liga, 3)]
    for d in consultar(con, "duplas").itertuples():
        fichas[d.equipo_id]["duplas"].append([d.uno, d.otro, int(d.games), int(d.ganados)])
    nombres = lugar.set_index("jugador_id")["jugador"]
    for b in llamativos(consultar(con, "bans")).itertuples():
        fila = {"campeon": b.campeon, "veces": int(b.veces), "posibles": int(b.posibles),
                "esperado": round(b.esperado, 1)}
        if b.sentido == "recibido":
            games, quien = max(((int(historial.get((i, b.campeon), 0)), i) for i in plantel[b.equipo_id]),
                               default=(0, None))
            fila["jugador"] = [nombres[quien], games] if games >= CONOCIDO else None
        lista = fichas[b.equipo_id]["respeto" if b.sentido == "recibido" else "bans"]
        if len(lista) < 6:
            lista.append(fila)
    SALIDA.write_text(json.dumps({"anio": anio, "equipos": fichas}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(fichas)} fichas de {anio}, "
          f"{sum(len(f['respeto']) for f in fichas.values())} bans de respeto")


def comprobar():
    """Los que llaman la atención en la primera mitad del año, ¿siguen pasando en la segunda?"""
    todo, tabla = cargar(), pd.read_parquet(TABLA)
    t = todo[todo["dia"].dt.year == todo["dia"].max().year]
    corte = t.drop_duplicates("game_id")["dia"].median()
    lugar = puestos(tabla)
    antes, despues = (consultar(conectar(x, tabla, lugar), "bans")
                      for x in (t[t["dia"] <= corte], t[t["dia"] > corte]))
    print(f"Corte: {corte:%d/%m/%Y}")
    print("Veces que pasó / veces esperables. Si fuera casualidad, la segunda mitad daría cerca de 1:")
    clave = ["sentido", "equipo_id", "campeon"]
    for sentido, g in llamativos(antes).groupby("sentido"):
        m = g.merge(despues[despues["posibles"] >= 10], on=clave, suffixes=("", "_despues"))
        mitades = [m["veces" + s].sum() / m["esperado" + s].sum() for s in ("", "_despues")]
        siguen = (m["veces_despues"] > m["esperado_despues"]).mean() * 100
        print(f"  {sentido}: {len(m)} casos; primera mitad {mitades[0]:.2f}, segunda {mitades[1]:.2f}; "
              f"el {siguen:.0f} % sigue por encima de lo esperable")


if __name__ == "__main__":
    accion = {"tabla": main, "comprobar": comprobar}.get(" ".join(sys.argv[1:]))
    if not accion:
        raise SystemExit(__doc__)
    accion()

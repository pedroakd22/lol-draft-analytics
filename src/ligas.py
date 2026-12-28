"""Compara cómo draftean LCK, LPL y LEC en el último año.

Uso:
  python src/ligas.py tabla       arma data/processed/ligas.json
  python src/ligas.py comprobar   ¿las diferencias siguen de una mitad del año a la otra?

Todo se compara dentro del mismo mes, porque el juego cambia con los parches. Las cuentas
están en sql/ligas_*.sql. No usa los modelos de predicción.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln

from baseline import cargar
from cliente import RAIZ
from fichas import conectar, consultar, puestos
from jugadores import TABLA
from plan import ROLES

LIGAS = ["LCK", "LPL", "LEC"]
INTERNACIONALES = ["Worlds", "MSI", "First Stand"]
SALIDA = RAIZ / "data" / "processed" / "ligas.json"
PUNTOS = 0.15    # diferencia mínima de presencia para mostrar un campeón
DESVIOS = 4      # y tiene que ser mucho mayor que la que daría el azar
MUESTRA = 15     # games con los que se cuenta la variedad
MEZCLAS = 2000   # veces que se reparten las ligas al azar para saber qué daría la casualidad
CLARO = 0.01     # como mucho 1 de cada 100 repartos al azar da una diferencia así


def leer_ligas():
    """La comparación ya armada, para la página. None si todavía no se corrió `tabla`."""
    return json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else None


def fuerza_de_ligas(df, vueltas=200):
    """Fuerza de cada liga según los cruces internacionales del último año. La media es 1.

    Es el método de Bradley-Terry: si A vale el doble que B, se espera que le gane 2 de cada
    3. A diferencia del porcentaje de victorias, tiene en cuenta contra quién jugó cada una.
    """
    g = df.dropna(subset=["gano"]).drop_duplicates(["game_id", "equipo_id"])
    g = g[g["dia"] > g["dia"].max() - pd.Timedelta(days=365)]
    afuera = g["liga"].isin(INTERNACIONALES)
    local = g[~afuera].groupby("equipo_id")["liga"].last()
    propia, rival = g.loc[afuera, "equipo_id"].map(local), g.loc[afuera, "rival_id"].map(local)
    vale = propia.notna() & rival.notna() & (propia != rival)
    propia, rival, gano = propia[vale], rival[vale], g.loc[afuera, "gano"][vale].astype(float)
    ligas = sorted(set(propia))
    cruces = pd.crosstab(propia, rival).reindex(index=ligas, columns=ligas, fill_value=0).to_numpy()
    ganados = gano.groupby(propia).sum().reindex(ligas).to_numpy()
    f = np.ones(len(ligas))
    for _ in range(vueltas):
        # Un triunfo y una derrota de más contra una liga media: nadie queda en cero ni en infinito
        f = (ganados + 1) / ((cruces / (f[:, None] + f)).sum(1) + 2 / (f + 1))
    return dict(sorted(zip(ligas, f.round(2).tolist()), key=lambda x: -x[1]))


def llamativos(c):
    """Campeones con una presencia muy distinta a la de las otras dos ligas."""
    c = c.assign(presencia=c["presente"] / c["posibles"], otras=c["esperado"] / c["posibles"])
    c["dif"] = c["presencia"] - c["otras"]
    p = c["otras"].clip(0.02, 0.98)
    c["desvios"] = c["dif"] / np.sqrt(p * (1 - p) / c["posibles"])
    c = c[(c["dif"].abs() >= PUNTOS) & (c["desvios"].abs() >= DESVIOS)]
    return c.sort_values("dif", key=abs, ascending=False)


def distintos(games, m=MUESTRA):
    """Cuántos campeones distintos se esperan en `m` games tomados al azar.

    `games` tiene una fila por game y una columna por campeón, con 1 si se eligió. Contar
    en todos los games daría ventaja a la liga que jugó más.
    """
    n, k = len(games), games.sum(0)
    formas = lambda x: gammaln(x + 1) - gammaln(m + 1) - gammaln(np.maximum(x - m, 0) + 1)
    # Chance de que un campeón no aparezca en ninguno de los `m`
    falta = np.where(n - k >= m, np.exp(formas(n - k) - formas(n)), 0)
    return float((1 - falta).sum())


def variedad(turnos, mezclas=MEZCLAS):
    """Campeones distintos por liga, y qué parte de los repartos al azar da tanta diferencia.

    Usa el primer game de cada serie: después, fearless obliga a variar. Solo entran los meses
    en que las tres ligas tienen games suficientes.
    """
    p = turnos[(turnos["tipo"] == "pick") & (turnos["game"] == 1) & turnos["liga"].isin(LIGAS)]
    meses = []
    for _, q in p.groupby(p["dia"].dt.month):
        liga = q.groupby("game_id")["liga"].first()
        if liga.value_counts().reindex(LIGAS, fill_value=0).min() >= MUESTRA:
            tabla = pd.crosstab(q["game_id"], q["campeon"]).loc[liga.index]
            meses.append((tabla.to_numpy(), liga.to_numpy()))
    if not meses:
        return None

    def medir(cambiar):
        return np.mean([[distintos(x[y == liga]) for liga in LIGAS]
                        for x, y in ((x, cambiar(y)) for x, y in meses)], axis=0)

    azar, real = np.random.default_rng(0), medir(lambda y: y)
    sueltos = [np.ptp(medir(azar.permutation)) for _ in range(mezclas)]
    return dict(zip(LIGAS, real)), float(np.mean(np.array(sueltos) >= np.ptp(real)))


def orden(equipos, mezclas=MEZCLAS):
    """Cuánto prioriza cada liga cada posición. El azar reparte equipos enteros entre las ligas."""
    t = equipos.pivot(index=["liga", "equipo_id"], columns="puesto", values="parte")[ROLES]
    liga, x = t.index.get_level_values("liga").to_numpy(), t.to_numpy()
    medir = lambda y: np.array([x[y == n].mean(0) for n in LIGAS])
    azar, real = np.random.default_rng(0), medir(liga)
    sueltos = np.array([np.ptp(medir(azar.permutation(liga)), axis=0) for _ in range(mezclas)])
    casualidad = (sueltos >= np.ptp(real, axis=0)).mean(0)
    return [(r, dict(zip(LIGAS, real[:, i])), float(casualidad[i])) for i, r in enumerate(ROLES)]


def cargar_anio():
    todo, tabla = cargar(), pd.read_parquet(TABLA)
    turnos = todo[(todo["dia"].dt.year == todo["dia"].max().year) & todo["liga"].isin(LIGAS)]
    return turnos, tabla, puestos(tabla)


def main():
    turnos, tabla, lugar = cargar_anio()
    con = conectar(turnos, tabla, lugar)
    games = turnos.groupby("liga")["game_id"].nunique()
    ligas = {n: {"games": int(games[n]), "campeones": []} for n in LIGAS}
    for f in llamativos(consultar(con, "ligas_campeones")).itertuples():
        ligas[f.liga]["campeones"].append({
            "campeon": f.campeon, "presencia": round(f.presencia, 3), "otras": round(f.otras, 3),
            "meses": int(f.meses), "iguales": int(f.meses_mas if f.dif > 0 else f.meses - f.meses_mas)})
    filas = orden(consultar(con, "ligas_orden"))
    v = variedad(turnos)
    if v:
        filas.append((None, *v))
    estilo = [{"puesto": r, "valores": {n: round(float(x), 3) for n, x in valores.items()},
               "claro": azar <= CLARO} for r, valores, azar in filas]
    SALIDA.write_text(json.dumps({"anio": int(turnos["dia"].max().year), "muestra": MUESTRA, "ligas": ligas,
                                  "estilo": estilo}, ensure_ascii=False), encoding="utf-8")
    for n in LIGAS:
        print(n, ", ".join(f"{c['campeon']} {100 * c['presencia']:.0f} % (otras {100 * c['otras']:.0f} %)"
                           for c in ligas[n]["campeones"]))
    for r, valores, azar in filas:
        print(f"{r or 'variedad':9}", "  ".join(f"{n} {x:.3g}" for n, x in valores.items()),
              f"  por azar: {100 * azar:.1f} %")


def comprobar():
    turnos, tabla, lugar = cargar_anio()
    corte = turnos.drop_duplicates("game_id")["dia"].median()
    mitades = [conectar(t, tabla, lugar) for t in (turnos[turnos["dia"] <= corte], turnos[turnos["dia"] > corte])]
    antes, despues = (consultar(c, "ligas_campeones") for c in mitades)
    m = llamativos(antes).merge(despues, on=["liga", "campeon"], suffixes=("", "_2"))
    signo, dif2 = np.sign(m["dif"]), (m["presente_2"] - m["esperado_2"]) / m["posibles_2"]
    print(f"Corte: {corte:%d/%m/%Y}. {len(m)} campeones llamativos en la primera mitad")
    print(f"  Diferencia media: {100 * m['dif'].abs().mean():.0f} puntos; en la segunda mitad, "
          f"{100 * (dif2 * signo).mean():.0f}. El {100 * (dif2 * signo > 0).mean():.0f} % sigue para el mismo lado")
    for nombre, c in zip(("Primera mitad", "Segunda mitad"), mitades):
        top = dict((r, v) for r, v, _ in orden(consultar(c, "ligas_orden"), mezclas=1))["top"]
        print(f"  {nombre}, top entre los 3 primeros:", "  ".join(f"{n} {100 * x:.0f} %" for n, x in top.items()))


if __name__ == "__main__":
    accion = {"tabla": main, "comprobar": comprobar}.get(" ".join(sys.argv[1:]))
    if not accion:
        raise SystemExit(__doc__)
    accion()

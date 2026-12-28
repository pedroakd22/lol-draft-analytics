"""Chances de ganar un game: ¿cuánto dice el draft y cuánto dicen los equipos?

Uso:
  python src/ganador.py validar   prueba configuraciones en junio y julio de 2026
  python src/ganador.py test      mide la versión elegida desde agosto

Compara capas, de la más simple a la más completa:
  lado      siempre la misma chance: la frecuencia con que gana el lado azul
  equipos   fuerza de cada equipo (Elo), experiencia y cómo va la serie
  campeones solo qué campeones eligió cada lado y quién abrió el draft
  draft     campeones + cuánto y cómo los usa cada jugador
  equipos+campeones y todo (equipos + draft): cuánto suma cada parte

Se predice con el draft terminado, cuando ya se sabe quién juega cada campeón.
"""
import sys
from collections import defaultdict
from itertools import combinations, product

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import INICIO_TEST, INICIO_VALIDACION, cargar
from cliente import RAIZ
from jugadores import TABLA
from modelo import CALENTAMIENTO

# Todas son diferencias: lado azul menos lado rojo
EQUIPOS = ["elo", "experiencia", "serie"]
CAMPEONES = ["fuerza", "sinergia", "enfrentamientos", "abre"]
JUGADORES = ["comodidad", "jugador_campeon"]
DRAFT = CAMPEONES + JUGADORES
CAPAS = {"campeones": CAMPEONES, "draft": DRAFT, "equipos": EQUIPOS,
         "equipos+campeones": EQUIPOS + CAMPEONES, "todo": EQUIPOS + DRAFT}
VELOCIDADES = (16, 32, 48, 64)  # cuánto mueve el Elo cada resultado
PRUDENCIA = (1000, 100, 10, 1)  # más grande = modelo más prudente
ELEGIDA = {"k": 48, "alpha": 100}


class Saldo:
    """Cuánto se ganó por encima de lo esperado, olvidando de a poco lo viejo.

    Se compara contra lo esperado según el Elo: si un campeón gana mucho solo
    porque lo eligen los mejores equipos, su saldo queda cerca de cero.
    """

    def __init__(self, vida, prudencia):
        self.vida, self.prudencia = vida, prudencia
        self.datos = {}

    def _al(self, clave, dia):
        suma, games, visto = self.datos.get(clave, (0.0, 0.0, dia))
        f = 0.5 ** ((dia - visto).days / self.vida)
        return suma * f, games * f

    def valor(self, clave, dia):
        suma, games = self._al(clave, dia)
        return suma / (games + self.prudencia)  # con pocos games tiende a cero

    def sumar(self, clave, dia, sorpresa):
        suma, games = self._al(clave, dia)
        self.datos[clave] = (suma + sorpresa, games + 1, dia)


def resumir_games(df, tabla):
    """Pasa de 20 filas por game a una, con los dos equipos y el ganador."""
    planteles = defaultdict(dict)
    for f in tabla.itertuples():
        planteles[f.game_id, f.equipo_id][f.campeon] = f.jugador_id
    # Con listas en vez de una tabla por game: tarda segundos y no casi un minuto
    filas = defaultdict(list)
    for f in df.itertuples():
        filas[f.game_id].append(f)
    games = []
    for gid, g in filas.items():
        if any(pd.isna(f.gano) for f in g):
            continue
        lados, primera = {}, {}
        for lado in ("blue", "red"):
            x = [f for f in g if f.lado == lado]
            primera[lado], eq = x[0], x[0].equipo_id
            picks = [f.campeon for f in x if f.tipo == "pick"]
            lados[lado] = (eq, picks, [planteles[gid, eq].get(c) for c in picks])
        f = g[0]
        games.append(dict(series_id=f.series_id, game_id=gid, game=f.game, dia=f.dia, liga=f.liga,
                          azul=lados["blue"], rojo=lados["red"],
                          abre=1 if primera["blue"].abre else -1, gano=int(primera["blue"].gano)))
    return games


def construir(games, k):
    """Arma una fila por game usando solo días anteriores y la serie en curso."""
    elo = defaultdict(lambda: 1500.0)
    campeon, pares = Saldo(45, 20), Saldo(120, 20)
    contra, propio = Saldo(120, 20), Saldo(180, 10)
    veces, total = defaultdict(int), defaultdict(int)
    filas = []

    def esperado(a, r):
        return 1 / (1 + 10 ** ((elo[r] - elo[a]) / 400))

    por_dia = defaultdict(list)
    for g in games:
        por_dia[g["dia"]].append(g)
    for dia in sorted(por_dia):
        marcador = defaultdict(int)
        for g in por_dia[dia]:
            sid = g["series_id"]
            v = {}
            for lado in ("azul", "rojo"):
                eq, picks, jug = g[lado]
                v[lado] = [
                    elo[eq] / 100,
                    np.mean([np.log1p(total[j]) for j in jug]),
                    marcador[sid, eq],
                    sum(campeon.valor(c, dia) for c in picks),
                    sum(pares.valor(tuple(sorted(p)), dia) for p in combinations(picks, 2)),
                    0.0,
                    np.mean([np.log1p(veces[j, c]) for j, c in zip(jug, picks)]),
                    sum(propio.valor((j, c), dia) for j, c in zip(jug, picks)),
                ]
            x = np.subtract(v["azul"], v["rojo"])
            x[5] = sum(contra.valor(p, dia) for p in product(g["azul"][1], g["rojo"][1]))
            filas.append((sid, g["game_id"], dia, g["liga"], g["game"], *x[:6], g["abre"], *x[6:], g["gano"]))
            marcador[sid, g["azul" if g["gano"] else "rojo"][0]] += 1
        # Recién al terminar el día se aprende de sus games
        for g in por_dia[dia]:
            (a, pa, ja), (r, pr, jr) = g["azul"], g["rojo"]
            sorpresa = g["gano"] - esperado(a, r)
            elo[a] += k * sorpresa
            elo[r] -= k * sorpresa
            for picks, jug, s in ((pa, ja, sorpresa), (pr, jr, -sorpresa)):
                for c, j in zip(picks, jug):
                    campeon.sumar(c, dia, s)
                    propio.sumar((j, c), dia, s)
                    veces[j, c] += 1
                    total[j] += 1
                for p in combinations(picks, 2):
                    pares.sumar(tuple(sorted(p)), dia, s)
            for x, y in product(pa, pr):
                contra.sumar((x, y), dia, sorpresa)
                contra.sumar((y, x), dia, -sorpresa)
    return pd.DataFrame(filas, columns=["series_id", "game_id", "dia", "liga", "game",
                                        *EQUIPOS, *DRAFT, "gano"])


class Fuerza:
    """La capa `equipos` lista para un game nuevo: fuerza y experiencia al día de hoy.

    Da lo mismo que `construir`, sin recalcular lo que esa capa no usa.
    """

    def __init__(self, modelo, games=()):
        self.modelo, self.k = modelo["modelos"]["equipos"], modelo["k"]
        self.elo, self.total = defaultdict(lambda: 1500.0), defaultdict(int)
        for g in sorted(games, key=lambda g: g["dia"]):
            self.aprender(g)

    def aprender(self, g):
        (a, _, ja), (r, _, jr) = g["azul"], g["rojo"]
        cambio = self.k * (g["gano"] - 1 / (1 + 10 ** ((self.elo[r] - self.elo[a]) / 400)))
        self.elo[a] += cambio
        self.elo[r] -= cambio
        for j in (*ja, *jr):
            self.total[j] += 1

    def chance_azul(self, azul, rojo, serie):
        """`azul` y `rojo` son (equipo, jugadores); `serie`, games ganados por azul menos rojo."""
        (a, ja), (r, jr) = azul, rojo
        experiencia = [np.mean([np.log1p(self.total[j]) for j in js]) for js in (ja, jr)]
        x = pd.DataFrame([[(self.elo[a] - self.elo[r]) / 100, experiencia[0] - experiencia[1], serie]],
                         columns=EQUIPOS)
        return float(self.modelo.predict_proba(x)[0, 1])


def logistica(train, columnas, alpha):
    m = make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha))
    return m.fit(train[columnas], train["gano"])


def medidas(y, p):
    """acierto y auc: más es mejor. logloss: menos es mejor, castiga la falsa seguridad."""
    return {"acierto": round(float(((p > 0.5) == y).mean() * 100), 1), "logloss": round(log_loss(y, p), 4),
            "auc": round(roc_auc_score(y, p), 3)}


def partir(t, corte):
    return t[(t["dia"] >= CALENTAMIENTO) & (t["dia"] < corte)], t[t["dia"] >= corte]


def validar(games):
    games = [g for g in games if g["dia"] < INICIO_TEST]  # el test ni se carga
    tablas = joblib.Parallel(n_jobs=len(VELOCIDADES))(
        joblib.delayed(construir)(games, k) for k in VELOCIDADES)
    for k, tabla in zip(VELOCIDADES, tablas):
        train, val = partir(tabla, INICIO_VALIDACION)
        print(f"\nElo K={k}, {len(train)} games para aprender y {len(val)} para medir")
        print("  lado             ", medidas(val["gano"], np.full(len(val), train["gano"].mean())))
        for a in PRUDENCIA:
            for capa, cols in CAPAS.items():
                p = logistica(train, cols, a).predict_proba(val[cols])[:, 1]
                print(f"  {capa:17} prudencia {a}: {medidas(val['gano'], p)}")
        for capa, cols in CAPAS.items():
            m = HistGradientBoostingClassifier(max_leaf_nodes=6, learning_rate=0.03, max_iter=120,
                                               min_samples_leaf=100, random_state=0)
            p = m.fit(train[cols], train["gano"]).predict_proba(val[cols])[:, 1]
            print(f"  {capa:17} árboles: {medidas(val['gano'], p)}")


def rango(series, dif, repeticiones=5000):
    """Rango del 95 % de una diferencia por game, resorteando series enteras."""
    s = pd.Series(np.asarray(dif, float)).groupby(np.asarray(series)).agg(["sum", "size"]).to_numpy()
    m = s[np.random.default_rng(0).integers(0, len(s), (repeticiones, len(s)))].sum(1)
    return np.percentile(m[:, 0] / m[:, 1], [2.5, 97.5])


def test(games):
    train, prueba = partir(construir(games, ELEGIDA["k"]), INICIO_TEST)
    y, sid = prueba["gano"].to_numpy(), prueba["series_id"]
    p = {"lado": np.full(len(y), train["gano"].mean())}
    modelos = {}
    for capa, cols in CAPAS.items():
        modelos[capa] = logistica(train, cols, ELEGIDA["alpha"])
        p[capa] = modelos[capa].predict_proba(prueba[cols])[:, 1]
    print(f"{len(prueba)} games de {sid.nunique()} series; el azul ganó {y.mean() * 100:.1f} %")
    for capa in p:
        print(f"  {capa:17} {medidas(y, p[capa])}")

    def costo(q):
        return -np.log(np.where(y == 1, q, 1 - q))

    def acierto(q):
        return (q > 0.5) == y

    for a, b in (("lado", "campeones"), ("lado", "equipos"), ("equipos", "equipos+campeones"), ("equipos", "todo")):
        d = rango(sid, costo(p[a]) - costo(p[b]))
        e = rango(sid, acierto(p[b]).astype(float) - acierto(p[a])) * 100
        print(f"  de {a} a {b}: baja del logloss {d.round(4).tolist()}, "
              f"cambio del acierto {e.round(1).tolist()} puntos (rangos 95 %)")

    print("\n¿Se cumplen las chances que da 'todo'?")
    fav = np.maximum(p["todo"], 1 - p["todo"])
    t = pd.DataFrame({"tramo": pd.cut(fav, [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1], include_lowest=True),
                      "dice": fav * 100, "pasa": acierto(p["todo"]) * 100})
    print(t.groupby("tramo", observed=True).agg(games=("dice", "size"), dice=("dice", "mean"),
                                               pasa=("pasa", "mean")).round(1).to_string())
    print("\nPeso de cada dato en 'todo' (positivo favorece a quien tiene más):")
    print(pd.Series(modelos["todo"][-1].coef_[0], CAPAS["todo"]).round(3).to_string())

    pd.DataFrame({"game_id": prueba["game_id"], "gano_azul": y, **p}).to_csv(
        RAIZ / "data" / "processed" / "resultados_ganador.csv", index=False)
    joblib.dump({"modelos": modelos, "capas": CAPAS, **ELEGIDA}, RAIZ / "modelos" / "modelo_ganador.joblib")


if __name__ == "__main__":
    if sys.argv[1:] not in (["validar"], ["test"]):
        raise SystemExit(__doc__)
    todos = resumir_games(cargar(), pd.read_parquet(TABLA))
    {"validar": validar, "test": test}[sys.argv[1]](todos)

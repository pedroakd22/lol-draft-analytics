"""Modelo de próximo pick o ban, comparado con el baseline en partidos nuevos.

Uso:
  python src/modelo.py validar   prueba configuraciones en junio y julio de 2026
  python src/modelo.py test      entrena la versión final y la mide desde agosto
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from baseline import (INICIO_TEST, INICIO_VALIDACION, TOPS, cargar, evaluar_baseline, resumen)
from cliente import RAIZ
from features import COLUMNAS, construir

CALENTAMIENTO = pd.Timestamp("2024-03-01", tz="UTC")  # antes hay poca historia para aprender
VENTANA = {"pick": 200, "ban": 100}                   # la mejor de cada uno en validación
CONFIGURACIONES = {
    "chico": dict(max_leaf_nodes=8, learning_rate=0.08, max_iter=200, min_samples_leaf=200),
    "mediano": dict(max_leaf_nodes=16, learning_rate=0.05, max_iter=300, min_samples_leaf=200),
    "grande": dict(max_leaf_nodes=48, learning_rate=0.05, max_iter=300, min_samples_leaf=100),
}
ELEGIDA = {"pick": "grande", "ban": "grande"}       # mejor top-5 en validación


def entrenar(datos, config):
    m = HistGradientBoostingClassifier(random_state=0, l2_regularization=1.0,
                                       early_stopping=False, **CONFIGURACIONES[config])
    return m.fit(np.concatenate(datos["x"]), np.concatenate(datos["y"]))


def medir(modelo, datos, tipo):
    """Ordena los candidatos de cada turno por puntaje y busca al real."""
    p = modelo.predict_proba(np.concatenate(datos["x"]))[:, 1]
    y = np.concatenate(datos["y"])
    filas, i = [], 0
    for sid, gid, turno, _, n in datos["info"]:
        q, real = p[i:i + n], y[i:i + n].argmax()
        filas.append((sid, gid, turno, tipo, int((q >= q[real]).sum())))
        i += n
    return pd.DataFrame(filas, columns=["series_id", "game_id", "turno", "tipo", "lugar"])


def separar(datos, corte):
    """Parte los ejemplos en antes y después de una fecha."""
    antes = [k for k, f in enumerate(datos["info"]) if f[3] < corte]
    luego = [k for k, f in enumerate(datos["info"]) if f[3] >= corte]
    return [{c: [datos[c][k] for k in ks] for c in ("x", "y", "info")} for ks in (antes, luego)]


def validar(df):
    df = df[df["dia"] < INICIO_TEST]  # el período de test ni se carga
    datos = construir(df, CALENTAMIENTO, INICIO_VALIDACION)
    for tipo in ("pick", "ban"):
        train, val = separar(datos[tipo], INICIO_VALIDACION)
        base = evaluar_baseline(df, VENTANA[tipo], INICIO_VALIDACION)
        print(f"\n{tipo}: baseline {resumen(base).loc[tipo].to_dict()}", flush=True)
        for nombre in CONFIGURACIONES:
            r = medir(entrenar(train, nombre), val, tipo)
            print(f"  {nombre}: {resumen(r).loc[tipo].to_dict()}", flush=True)


def intervalo(base, modelo, k, repeticiones=2000):
    """Rango del 95 % para la mejora, resorteando series enteras.

    Los turnos de una serie se parecen entre sí: contarlos como independientes
    haría parecer el resultado más seguro de lo que es.
    """
    j = base.merge(modelo, on=["series_id", "game_id", "turno", "tipo"], suffixes=("_b", "_m"))
    assert len(j) == len(base) == len(modelo)
    dif = (j["lugar_m"] <= k).astype(int) - (j["lugar_b"] <= k).astype(int)
    por_serie = dif.groupby(j["series_id"]).agg(["sum", "size"]).to_numpy()
    azar = np.random.default_rng(0)
    m = por_serie[azar.integers(0, len(por_serie), (repeticiones, len(por_serie)))].sum(1)
    return np.percentile(m[:, 0] / m[:, 1] * 100, [2.5, 97.5]).round(1)


def test(df):
    datos = construir(df, CALENTAMIENTO, INICIO_TEST)
    bases, modelos, guardar = [], [], {}
    for tipo in ("pick", "ban"):
        train, prueba = separar(datos[tipo], INICIO_TEST)
        guardar[tipo] = entrenar(train, ELEGIDA[tipo])
        m = medir(guardar[tipo], prueba, tipo)
        b = evaluar_baseline(df, VENTANA[tipo], INICIO_TEST)
        b = b[b["tipo"] == tipo]
        print(f"\n{tipo}: {len(m)} turnos de {m['game_id'].nunique()} games")
        print("  baseline", resumen(b).loc[tipo].to_dict())
        print("  modelo  ", resumen(m).loc[tipo].to_dict())
        for k in TOPS:
            print(f"  mejora top-{k}, rango 95 %: {intervalo(b, m, k).tolist()} puntos")
        bases.append(b)
        modelos.append(m)
    r = pd.concat(bases).merge(pd.concat(modelos), on=["series_id", "game_id", "turno", "tipo"],
                               suffixes=("_baseline", "_modelo"))
    r.to_csv(RAIZ / "data" / "processed" / "resultados_test.csv", index=False)
    (RAIZ / "modelos").mkdir(exist_ok=True)
    joblib.dump({"modelos": guardar, "columnas": COLUMNAS}, RAIZ / "modelos" / "modelo.joblib")


if __name__ == "__main__":
    if sys.argv[1:] not in (["validar"], ["test"]):
        raise SystemExit(__doc__)
    {"validar": validar, "test": test}[sys.argv[1]](cargar())

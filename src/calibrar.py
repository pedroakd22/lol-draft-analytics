"""Convierte los puntajes del modelo en porcentajes que se cumplan.

Uso:
  python src/calibrar.py validar   prueba con junio y julio de 2026 si hace falta un ajuste
  python src/calibrar.py test      comprueba desde agosto si los porcentajes se cumplen

El modelo puntúa a cada campeón por separado, así que los puntajes de un turno no
suman 100 %. Acá se reparten en proporción a exp(nitidez * puntaje). Con nitidez
mayor a 1 el favorito se despega más; con menor a 1, el reparto es más parejo. El
orden de los campeones no cambia, así que el top-1, top-3 y top-5 tampoco.

En validación, ajustar la nitidez mejoró el log loss en 0,003 o menos. Por eso se
usa 1: es más simple y casi igual de bueno.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from baseline import INICIO_TEST, INICIO_VALIDACION, cargar
from cliente import RAIZ
from features import construir
from jugadores import TABLA, ConJugadores
from modelo import CALENTAMIENTO, ELEGIDA, entrenar, separar

MITAD = pd.Timestamp("2026-07-01", tz="UTC")
TRAMOS = [0, .02, .05, .1, .2, .3, .5, 1]
# Turno en que empieza cada tramo del draft: bans y picks iniciales y finales
SEGUNDA_FASE = 13
SIN_AJUSTE = {"inicio": 1.0, "final": 1.0}


def probabilidades(puntajes, nitidez=1.0):
    """Reparte el 100 % entre los candidatos de un turno."""
    z = nitidez * np.asarray(puntajes)
    e = np.exp(z - z.max())  # restar el máximo evita números enormes
    return e / e.sum()


def fase(turno):
    return "final" if turno >= SEGUNDA_FASE else "inicio"


def puntuar(modelo, datos):
    """Un registro por turno: (serie, turno, día, puntajes, lugar del elegido)."""
    z = modelo.decision_function(np.concatenate(datos["x"]))
    salida, i = [], 0
    for y, (sid, _, turno, dia, n) in zip(datos["y"], datos["info"]):
        salida.append((sid, turno, dia, z[i:i + n], int(y.argmax())))
        i += n
    return salida


def costo(turnos, nitidez=SIN_AJUSTE):
    """Log loss por turno: menos es mejor. Castiga dar poca chance a lo que pasó."""
    return np.array([-np.log(probabilidades(z, nitidez[fase(t)])[k]) for _, t, _, z, k in turnos])


def mejor_nitidez(turnos):
    r = minimize_scalar(lambda a: costo(turnos, {"inicio": a, "final": a}).mean(),
                        bounds=(0.2, 3), method="bounded")
    return round(float(r.x), 3)


def por_fase(turnos):
    return {f: mejor_nitidez([t for t in turnos if fase(t[1]) == f]) for f in ("inicio", "final")}


def una_sola(turnos):
    a = mejor_nitidez(turnos)
    return {"inicio": a, "final": a}


def tabla_calibracion(turnos):
    """Agrupa a los candidatos por la chance que se les dio y mira cuántos salieron."""
    p = [probabilidades(z) for _, _, _, z, _ in turnos]
    salio = [np.arange(len(z)) == k for _, _, _, z, k in turnos]
    d = pd.DataFrame({"dice": np.concatenate(p) * 100, "pasa": np.concatenate(salio) * 100})
    d["tramo"] = pd.cut(d["dice"] / 100, TRAMOS, include_lowest=True)
    return d.groupby("tramo", observed=True).agg(
        casos=("dice", "size"), dice=("dice", "mean"), pasa=("pasa", "mean")).round(1)


def validar(df):
    df = df[df["dia"] < INICIO_TEST]  # el período de test ni se carga
    tabla = pd.read_parquet(TABLA)
    datos = construir(df, CALENTAMIENTO, INICIO_VALIDACION,
                      constructor=lambda c: ConJugadores(c, tabla))
    for tipo in ("pick", "ban"):
        train, val = separar(datos.pop(tipo), INICIO_VALIDACION)
        turnos = puntuar(entrenar(train, ELEGIDA[tipo]), val)
        # Se ajusta con junio y se compara en julio: así no se corrige a sí mismo
        junio = [t for t in turnos if t[2] < MITAD]
        julio = [t for t in turnos if t[2] >= MITAD]
        print(f"\n{tipo}: {len(junio)} turnos de junio y {len(julio)} de julio")
        opciones = {"sin ajuste": lambda _: SIN_AJUSTE, "una sola": una_sola, "por fase": por_fase}
        for nombre, f in opciones.items():
            n = f(junio)
            print(f"  {nombre}: {n} -> log loss {costo(julio, n).mean():.4f}", flush=True)
        print(tabla_calibracion(turnos).to_string(), flush=True)


def test(df):
    """Usa el modelo ya guardado: no lo vuelve a entrenar."""
    modelos = joblib.load(RAIZ / "modelos" / "modelo_jugadores.joblib")["modelos"]
    tabla = pd.read_parquet(TABLA)
    datos = construir(df, INICIO_TEST, INICIO_TEST, constructor=lambda c: ConJugadores(c, tabla))
    for tipo in ("pick", "ban"):
        turnos = puntuar(modelos[tipo], datos.pop(tipo))
        azar = np.mean([np.log(len(z)) for _, _, _, z, _ in turnos])
        print(f"\n{tipo}: {len(turnos)} turnos. Log loss: al azar {azar:.3f}, "
              f"modelo {costo(turnos).mean():.3f}")
        print(tabla_calibracion(turnos).to_string())
        for nombre, k in (("primero", 1), ("top-5", 5)):
            for f in ("inicio", "final"):
                p = [(np.sort(q)[::-1][:k].sum(), (q >= q[i]).sum() <= k)
                     for q, i in ((probabilidades(z), i)
                                  for _, t, _, z, i in turnos if fase(t) == f)]
                dice, pasa = np.mean(p, axis=0) * 100
                print(f"  {nombre}, {f}: dice {dice:.1f} %, pasa {pasa:.1f} %")


if __name__ == "__main__":
    if sys.argv[1:] not in (["validar"], ["test"]):
        raise SystemExit(__doc__)
    {"validar": validar, "test": test}[sys.argv[1]](cargar())

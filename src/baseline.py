"""Baseline: predice los campeones más elegidos en los últimos N games.

Es la vara mínima: un modelo más complejo solo vale la pena si la supera.
"""
import numpy as np
import pandas as pd

from cliente import RAIZ

# Corte temporal: se aprende del pasado y se mide en el futuro
INICIO_VALIDACION = pd.Timestamp("2026-06-01", tz="UTC")  # para elegir la configuración
INICIO_TEST = pd.Timestamp("2026-08-01", tz="UTC")        # se mira una sola vez, al final
VENTANAS = (50, 100, 200, 400, 800)
TOPS = (1, 3, 5)


def cargar():
    df = pd.read_parquet(RAIZ / "data" / "processed" / "draft.parquet")
    df["dia"] = df["fecha"].dt.floor("D")
    return df


def bloqueados(texto):
    return set(texto.split("|")) if texto else set()


def posicion(puntajes, disponibles, real):
    """Lugar que ocupa el campeón real en el ranking (1 = primer candidato).

    Ante un empate cuenta como peor lugar, para no regalar aciertos.
    """
    return int((puntajes[disponibles] >= puntajes[real]).sum())


def evaluar_baseline(df, ventana, desde, hasta=None):
    """Devuelve el lugar del campeón real en cada turno del período."""
    campeones = {c: i for i, c in enumerate(sorted(df["campeon"].unique()))}
    historia = []  # un par (picks, bans) por game ya jugado
    salida = []
    for dia, del_dia in df.groupby("dia", sort=True):
        if hasta is not None and dia >= hasta:
            break
        # Solo cuentan los días anteriores: lo de hoy todavía no pasó
        if dia >= desde:
            frec = {}
            for tipo in ("pick", "ban"):
                frec[tipo] = np.zeros(len(campeones))
                for g in historia[-ventana:]:
                    frec[tipo][g[tipo]] += 1
        nuevos = []
        for _, g in del_dia.groupby("game_id", sort=False):
            idx = g["campeon"].map(campeones).to_numpy()
            tipos = g["tipo"].to_numpy()
            nuevos.append({t: idx[tipos == t] for t in ("pick", "ban")})
            if dia < desde:
                continue
            libre = np.ones(len(campeones), bool)
            libre[[campeones[c] for c in bloqueados(g["bloqueados"].iloc[0]) if c in campeones]] = False
            for turno, (i, tipo) in enumerate(zip(idx, tipos), 1):
                libre[i] = True  # el elegido siempre fue posible
                salida.append((g["series_id"].iloc[0], g["game_id"].iloc[0], turno, tipo,
                               posicion(frec[tipo], libre, i)))
                libre[i] = False
        historia += nuevos
    return pd.DataFrame(salida, columns=["series_id", "game_id", "turno", "tipo", "lugar"])


def resumen(resultado):
    """Top-k accuracy: % de turnos en que el real está entre los k primeros."""
    return pd.DataFrame({f"top-{k}": resultado.groupby("tipo")["lugar"].apply(
        lambda s: (s <= k).mean() * 100) for k in TOPS}).round(1)


def elegir_ventana(df):
    """Prueba cada N en validación y se queda con el de mejor top-5."""
    puntos = {"pick": {}, "ban": {}}
    for n in VENTANAS:
        r = resumen(evaluar_baseline(df, n, INICIO_VALIDACION, INICIO_TEST))
        for tipo in puntos:
            puntos[tipo][n] = (r.loc[tipo, "top-5"], r.loc[tipo, "top-3"])
        print(f"  últimos {n} games -> picks {r.loc['pick'].to_dict()} | bans {r.loc['ban'].to_dict()}")
    # Si empatan en top-5, decide el top-3
    return {tipo: max(p, key=p.get) for tipo, p in puntos.items()}


def main():
    df = cargar()
    print("Validación (junio y julio de 2026):")
    print("Mejor ventana, en games:", elegir_ventana(df))


if __name__ == "__main__":
    main()

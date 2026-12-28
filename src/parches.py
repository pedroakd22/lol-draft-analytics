"""Junta qué campeones mejoró o empeoró cada parche, según las notas oficiales de Riot.

Uso:
  python src/parches.py tabla       baja las notas que falten y arma parches.parquet
  python src/parches.py validar     mide si ayudan a predecir en junio y julio de 2026
  python src/parches.py temporada   lo mismo en el arranque de 2026 (14/1 al 28/2)

Las notas dicen el valor de antes y el de después ("Damage: 80 ⇒ 90"), pero no siempre
dicen si es una mejora. Se deduce: más daño es a favor y más enfriamiento es en contra.
Solo se lee la sección de campeones: no incluye correcciones de emergencia, objetos ni runas.
"""
import re
import sys
import time
from html import unescape

import numpy as np
import pandas as pd
import requests

from baseline import INICIO_TEST, INICIO_VALIDACION, TOPS, cargar, resumen
from cliente import RAIZ
from features import construir
from jugadores import TABLA, ConJugadores
from modelo import CALENTAMIENTO, ELEGIDA, entrenar, intervalo, medir, separar

INDICE = "https://www.leagueoflegends.com/en-us/news/tags/patch-notes/"
NOTAS = "https://www.leagueoflegends.com/en-us/news/game-updates/"
CRUDOS = RAIZ / "data" / "raw" / "parches"
TABLA_PARCHES = RAIZ / "data" / "processed" / "parches.parquet"
PRIMERO = (14, 1)
# En estos datos, que el número suba es malo para el campeón
AL_REVES = re.compile(r"cooldown|cost|recharge|cast time|delay|wind-?up|lockout|self[- ]damage|"
                      r"damage taken|channel time|charge time|time to|energy|downtime", re.I)


def numero(texto):
    """'16.4' -> (16, 4), para ordenar bien: 16.10 viene después de 16.9."""
    return tuple(int(x) for x in texto.split("."))


def _parche(enlace):
    """Del enlace al número que usa GRID: las notas 26.4 son el parche 16.4."""
    m = re.search(r"patch-(?:20)?(\d+)-(?:s1-)?(\d+)-notes", enlace)
    anio, n = int(m[1]), int(m[2])
    return (anio - 10 if anio > 20 else anio), n


def bajar():
    """Guarda cada página una sola vez, con una pausa entre pedidos."""
    CRUDOS.mkdir(parents=True, exist_ok=True)
    r = requests.get(INDICE, timeout=30)
    r.raise_for_status()
    for enlace in sorted(set(re.findall(r"game-updates/((?:[a-z-]*)patch-[0-9s-]+-notes)", r.text))):
        p = _parche(enlace)
        archivo = CRUDOS / f"{p[0]}.{p[1]}.html"
        if p < PRIMERO or archivo.exists():
            continue
        n = requests.get(NOTAS + enlace + "/", timeout=30)
        if n.ok:
            archivo.write_text(n.text, encoding="utf-8")
        else:
            print(f"  {p[0]}.{p[1]}: no disponible (HTTP {n.status_code})")
        time.sleep(0.5)


def limpio(html):
    texto = unescape(re.sub(r"<[^>]*>", "", html)).replace("’", "'")
    return " ".join(texto.split())


def signo(nombre, antes, despues):
    """1 si el cambio favorece al campeón, -1 si lo perjudica, 0 si no se puede saber."""
    a, d = ([float(x) for x in re.findall(r"\d*\.?\d+", t)] for t in (antes, despues))
    if not a or not d:
        return 0
    if len(a) == len(d):
        dif = sum((y - x) / max(x, y, 1e-9) for x, y in zip(a, d))
    elif re.fullmatch(r"[\d\s./%s-]+", antes + despues):  # cambió la cantidad de niveles
        dif = sum(d) / len(d) - sum(a) / len(a)
    else:
        return 0
    s = (dif > 1e-9) - (dif < -1e-9)
    return -s if AL_REVES.search(nombre) else s


def leer(html):
    """Un registro por campeón: (campeón, cambio, detalle)."""
    m = re.search(r'<h2[^>]*id="patch-champions?"[^>]*>', html)
    if not m:
        return []
    zona = html[m.end():]
    zona = zona[:zona.find("<h2")]
    salida = []
    for bloque in re.split(r"<h3[^>]*>", zona)[1:]:
        campeon, _, resto = bloque.partition("</h3>")
        campeon = limpio(campeon).replace("Nunu and", "Nunu &")
        if len(campeon) > 20:
            continue  # un título mal puesto en la página, no un campeón
        habilidad, signos, detalle = "", [], []
        for etiqueta, texto in re.findall(r"<(h4|li)[^>]*>(.*?)</\1>", resto, re.S):
            texto = limpio(texto)
            if etiqueta == "h4":
                habilidad = texto
            elif "⇒" in texto:
                nombre, _, valores = texto.partition(":")
                antes, _, despues = valores.partition("⇒")
                signos.append(signo(nombre, antes, despues))
                detalle.append(f"{habilidad} | {texto}")
        a_favor, en_contra = signos.count(1), signos.count(-1)
        cambio = ("mejora" if a_favor and not en_contra else
                  "empeora" if en_contra and not a_favor else "ajuste")
        salida.append((campeon, cambio, a_favor, en_contra, "\n".join(detalle)))
    return salida


def armar():
    filas = [(f.stem, *c) for f in CRUDOS.glob("*.html") for c in leer(f.read_text(encoding="utf-8"))]
    t = pd.DataFrame(filas, columns=["parche", "campeon", "cambio", "a_favor", "en_contra", "detalle"])
    t = t.sort_values("parche", key=lambda s: s.map(numero), kind="stable")
    t.to_parquet(TABLA_PARCHES, index=False)
    return t


NUEVAS_PARCHE = ["parche_favor", "parche_toco", "parche_pendiente", "parche_visto"]
ANTERIORES = 6  # cuántos parches para atrás se miran


class ConParches(ConJugadores):
    """Agrega qué le hizo el parche a cada campeón, a la derecha de las demás columnas.

    Un cambio importa sobre todo mientras los partidos recientes todavía no lo reflejan.
    `parche_pendiente` suma los cambios pesándolos por la parte de esos partidos que se
    jugó antes de cada uno.
    """

    def __init__(self, campeones, tabla, parches):
        super().__init__(campeones, tabla)
        self.orden = {p: k for k, p in enumerate(sorted(parches["parche"].unique(), key=numero))}
        self.favor = np.zeros((len(self.orden), self.n))
        self.toco = np.zeros((len(self.orden), self.n))
        for f in parches[parches["campeon"].isin(self.id)].itertuples():
            k, i = self.orden[f.parche], self.id[f.campeon]
            self.toco[k, i] = 1
            self.favor[k, i] = {"mejora": 1, "empeora": -1}.get(f.cambio, 0)
        self.jugados = np.zeros(len(self.orden))  # games recientes por parche

    def avanzar(self, dia):
        if self.dia is not None:
            self.jugados *= 0.5 ** ((dia - self.dia).days / self.reciente.vida)
        super().avanzar(dia)

    def aprender(self, g):
        super().aprender(g)
        k = self.orden.get(g["parche"].iloc[0])
        if k is not None:
            self.jugados[k] += 1

    def turnos(self, g, previos):
        k = self.orden.get(g["parche"].iloc[0])
        datos = np.full((self.n, len(NUEVAS_PARCHE)), np.nan, np.float32)  # sin parche: no se sabe
        if k is not None:
            total = self.jugados.sum()
            desde = max(0, k - ANTERIORES)
            antes = [self.jugados[:q].sum() / total if total else 1 for q in range(desde, k + 1)]
            datos[:, 0], datos[:, 1] = self.favor[k], self.toco[k]
            datos[:, 2] = np.array(antes) @ self.favor[desde:k + 1]
            datos[:, 3] = self.jugados[k] / total if total else 0
        for tipo, cand, x, real in super().turnos(g, previos):
            yield tipo, cand, np.hstack([x, datos[cand]]), real


def comparar(df, corte):
    """Entrena con y sin parches, con los mismos ejemplos, y mide desde `corte`."""
    tabla, parches = pd.read_parquet(TABLA), pd.read_parquet(TABLA_PARCHES)
    datos = construir(df, CALENTAMIENTO, corte,
                      constructor=lambda c: ConParches(c, tabla, parches))
    for tipo in ("pick", "ban"):
        train, prueba = separar(datos.pop(tipo), corte)
        recorte = [{**d, "x": [x[:, :-len(NUEVAS_PARCHE)] for x in d["x"]]} for d in (train, prueba)]
        sin = medir(entrenar(recorte[0], ELEGIDA[tipo]), recorte[1], tipo)
        con = medir(entrenar(train, ELEGIDA[tipo]), prueba, tipo)
        print(f"\n{tipo}: {con['game_id'].nunique()} games desde {corte:%d/%m/%Y}")
        print("  sin parches", resumen(sin).loc[tipo].to_dict())
        print("  con parches", resumen(con).loc[tipo].to_dict())
        for k in TOPS:
            print(f"  cambio top-{k}, rango 95 %: {intervalo(sin, con, k).tolist()} puntos", flush=True)


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) == 2 else ""
    if accion == "tabla":
        bajar()
        t = armar()
        print(f"{t['parche'].nunique()} parches, del {t['parche'].iloc[0]} al {t['parche'].iloc[-1]}")
        print(t["cambio"].value_counts().to_string())
    elif accion in ("validar", "temporada"):
        # El período de test (desde agosto) no se usa en ninguno de los dos
        corte, fin = {"validar": (INICIO_VALIDACION, INICIO_TEST),
                      "temporada": (pd.Timestamp("2026-01-01", tz="UTC"),
                                    pd.Timestamp("2026-03-01", tz="UTC"))}[accion]
        todo = cargar()
        comparar(todo[todo["dia"] < fin], corte)
    else:
        raise SystemExit(__doc__)

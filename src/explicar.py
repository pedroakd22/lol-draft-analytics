"""Explica por qué el modelo propone a un campeón.

Para cada campeón se mide cuánto empuja cada grupo de datos (meta, equipo, jugadores...)
su puntaje respecto de los 20 candidatos más fuertes del turno. Contra todos los
campeones ganaría siempre "está de moda", y eso no dice por qué este y no otro bueno.

Se usan valores de Shapley: se prueban todas las combinaciones de grupos, cambiando los
que faltan por los de los otros candidatos, y se promedia lo que aporta cada uno. La suma
de los aportes da exactamente la diferencia entre el puntaje del campeón y el promedio
de esos 20.

Un grupo se muestra como razón solo si empuja a favor y si el hecho que se cuenta se ve
en los partidos. Explica qué mira el modelo, no qué está pensando el equipo.
"""
from collections import Counter
from itertools import combinations, product
from math import factorial

import numpy as np

from features import COLUMNAS
from jugadores import NUEVAS

GRUPOS = {
    "meta": ["pick_reciente", "pick_largo", "pick_si_disponible", "ban_reciente", "ban_largo",
             "liga_pick", "liga_ban", "puesto_pick", "puesto_ban"],
    "momento": ["fase_reciente"],
    "equipo": ["equipo_pick", "equipo_ban"],
    "rival": ["rival_pick", "rival_ban"],
    "companeros": ["afinidad_media", "afinidad_min"],
    "enfrente": ["contra_media", "contra_max"],
    "serie": ["serie_ban_equipo", "serie_ban_rival", "serie_pick_equipo", "serie_pick_rival"],
    "jugadores": NUEVAS,
}
# Turno, lado, quién abre, etc. son iguales para todos los candidatos: no distinguen a nadie
TODAS = COLUMNAS + NUEVAS
INDICES = {g: [TODAS.index(c) for c in cols] for g, cols in GRUPOS.items()}

MINIMO = 0.2         # aporte más chico que se muestra: sube las chances relativas un 22 %
FONDO = 20           # contra cuántos candidatos se compara
RAZONES = 2          # cuántas razones se muestran por campeón
GAMES_META, GAMES_EQUIPO = 100, 20


def aportes(modelo, x, cuantos):
    """Cuánto suma o resta cada grupo al puntaje de los primeros `cuantos` candidatos.

    `x` trae los candidatos ordenados por puntaje, del más al menos probable.
    """
    x, filas = x[:FONDO], range(cuantos)
    # Un grupo igual para todos no puede aportar nada: se saltea para ahorrar cuentas
    activos = [g for g, cols in INDICES.items() if (x[:, cols] != x[0, cols]).any()]
    m, n = len(activos), len(x)
    lotes, claves = [], []
    for tam in range(m + 1):
        for s in combinations(range(m), tam):
            cols = [c for k in s for c in INDICES[activos[k]]]
            for f in filas:
                mezcla = x.copy()
                mezcla[:, cols] = x[f, cols]
                lotes.append(mezcla)
                claves.append((s, f))
    z = modelo.decision_function(np.concatenate(lotes)).reshape(-1, n).mean(1)
    valor = dict(zip(claves, z))
    salida = []
    for f in filas:
        a = dict.fromkeys(GRUPOS, 0.0)
        for k, g in enumerate(activos):
            otros = [j for j in range(m) if j != k]
            for tam in range(m):
                peso = factorial(tam) * factorial(m - tam - 1) / factorial(m)
                for s in combinations(otros, tam):
                    con = tuple(sorted((*s, k)))
                    a[g] += peso * (valor[con, f] - valor[s, f])
        salida.append(a)
    return salida


class Historial:
    """Conteos simples de partidos, para respaldar cada razón con un número real."""

    def __init__(self, pasado, tabla):
        self.anio = pasado["dia"].max().year
        ids = pasado["game_id"].unique()
        ultimos = pasado[pasado["game_id"].isin(ids[-GAMES_META:])]
        self.meta = {t: Counter(ultimos.loc[ultimos["tipo"] == t, "campeon"]) for t in ("pick", "ban")}
        self.meta_games = min(GAMES_META, len(ids))
        self.equipo, self.equipo_games = {}, {}
        for e, g in pasado.groupby("equipo_id"):
            propios = g["game_id"].unique()[-GAMES_EQUIPO:]
            g = g[g["game_id"].isin(propios)]
            self.equipo_games[e] = len(propios)
            self.equipo[e] = {t: Counter(g.loc[g["tipo"] == t, "campeon"]) for t in ("pick", "ban")}
        actual = pasado[pasado["dia"].dt.year == self.anio]
        self.juntos, self.contra = Counter(), Counter()
        picks = actual[actual["tipo"] == "pick"]
        for _, g in picks.groupby("game_id", sort=False):
            a, b = (list(l["campeon"]) for _, l in g.groupby("lado"))
            for lado in (a, b):
                self.juntos.update(frozenset(p) for p in combinations(lado, 2))
            self.contra.update(frozenset(p) for p in product(a, b))
        t = tabla[tabla["game_id"].isin(set(actual["game_id"]))]
        self.jugador = Counter(zip(t["jugador_id"], t["campeon"]))
        self.nombre = dict(zip(tabla["jugador_id"], tabla["jugador"]))


def veces(n):
    return "1 vez" if n == 1 else f"{n} veces"


def frase(grupo, campeon, t, h):
    """Cuenta el hecho detrás de un grupo, o None si los partidos no lo respaldan.

    `t` describe el turno: tipo, equipo, rival, nombres, picks, titulares y datos.
    """
    pick = t["tipo"] == "pick"
    propio, otro = (t["equipo"], t["rival"]) if pick else (t["rival"], t["equipo"])
    dato = t["datos"]
    if grupo == "meta":
        n = h.meta[t["tipo"]][campeon]
        if n >= 0.1 * h.meta_games:
            return f"{'elegido' if pick else 'baneado'} en {n} de los últimos {h.meta_games} games"
    elif grupo == "momento":
        if dato["momento_puesto"] < 15:
            return f"suele {'elegirse' if pick else 'banearse'} a esta altura del draft"
    elif grupo == "equipo":
        e = t["equipo"]
        n = h.equipo.get(e, {}).get(t["tipo"], {}).get(campeon, 0)
        if n >= 2:
            return (f"{t['nombre'][e]} lo {'eligió' if pick else 'baneó'} en {n} "
                    f"de sus últimos {h.equipo_games[e]} games")
    elif grupo == "rival":
        e = t["rival"]
        n = h.equipo.get(e, {}).get("pick", {}).get(campeon, 0)
        if n >= 2:
            return f"{t['nombre'][e]} lo eligió en {n} de sus últimos {h.equipo_games[e]} games"
    elif grupo in ("companeros", "enfrente"):
        cuenta = h.juntos if grupo == "companeros" else h.contra
        afinidad = dato[grupo]  # campeón ya elegido -> cuánto más de lo esperado coinciden
        pares = [(a, c, cuenta[frozenset((campeon, c))]) for c, a in afinidad.items()]
        pares = [p for p in pares if p[0] > 0.1 and p[2] >= 3]
        if pares:
            _, c, n = max(pares)
            if grupo == "companeros":
                de = "" if pick else f" de {t['nombre'][propio]}"
                return f"combina con {c}{de}: juntos en {n} games de {h.anio}"
            return f"suele salir contra {c}: {veces(n)} en {h.anio}"
    elif grupo == "serie":
        for e, tipo, verbo in ((t["equipo"], "ban", "baneó"), (t["rival"], "ban", "baneó"),
                               (t["equipo"], "pick", "eligió"), (t["rival"], "pick", "eligió")):
            if campeon in t["serie"][e, tipo]:
                return f"{t['nombre'][e]} ya lo {verbo} en esta serie"
    elif grupo == "jugadores":
        n, j = max((h.jugador[j, campeon], j) for j in t["titulares"][propio])
        if n >= 3:
            return f"{h.nombre[j]} lo jugó {veces(n)} en {h.anio}"
    return None


def razones(aporte, campeon, turno, historial):
    """Las razones que más empujan a favor, de mayor a menor."""
    salida = []
    for g, a in sorted(aporte.items(), key=lambda p: -p[1]):
        if a < MINIMO or len(salida) == RAZONES:
            break
        f = frase(g, campeon, turno, historial)
        if f:
            salida.append({"grupo": g, "texto": f, "aporte": round(a, 3)})
    return salida

"""Describe con números a cada campeón disponible en cada turno del draft.

Regla de oro: para un turno solo se usa lo que se sabía en ese momento, es decir,
los games de días anteriores, los games previos de la serie y los turnos ya hechos.
"""
from collections import defaultdict

import numpy as np

from baseline import bloqueados

COLUMNAS = [
    "pick_reciente", "pick_largo", "pick_si_disponible", "ban_reciente", "ban_largo",
    "fase_reciente", "liga_pick", "liga_ban",
    "equipo_pick", "equipo_ban", "rival_pick", "rival_ban",
    "afinidad_media", "afinidad_min", "contra_media", "contra_max",
    "serie_ban_equipo", "serie_ban_rival", "serie_pick_equipo", "serie_pick_rival",
    "puesto_pick", "puesto_ban", "turno", "abre", "lado_azul", "game", "fearless",
]


def fase(turno):
    """Tramo del draft: primeros bans, primeros picks, etc., de a 1 o 2 turnos."""
    return [0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 7, 8, 8, 9, 10, 10, 11][turno - 1]


class Memoria:
    """Conteos que se van olvidando: lo de hace `vida` días pesa la mitad."""

    def __init__(self, vida, n):
        self.vida, self.dia = vida, None
        self.pick, self.ban = np.zeros(n), np.zeros(n)
        self.libre = np.zeros(n)  # games en los que el campeón se podía pickear
        self.games = 0.0

    def avanzar(self, dia):
        if self.dia is not None:
            f = 0.5 ** ((dia - self.dia).days / self.vida)
            for a in (self.pick, self.ban, self.libre):
                a *= f
            self.games *= f
        self.dia = dia

    def tasa(self, que, suavizado=1.0):
        return getattr(self, que) / (self.games + suavizado)


class Constructor:
    def __init__(self, campeones):
        self.id = {c: i for i, c in enumerate(campeones)}
        n = self.n = len(campeones)
        self.reciente, self.largo = Memoria(10, n), Memoria(45, n)
        self.liga = defaultdict(lambda: Memoria(20, n))
        self.equipo = defaultdict(lambda: Memoria(60, n))
        self.fases = np.zeros((12, n))
        # Cuántas veces salieron juntos en un equipo, o enfrentados
        self.juntos, self.contra = np.zeros((n, n)), np.zeros((n, n))
        self.dia = None

    def avanzar(self, dia):
        """Pasa a un día nuevo y olvida un poco lo viejo."""
        if self.dia is not None:
            d = (dia - self.dia).days
            self.fases *= 0.5 ** (d / 15)
            self.juntos *= 0.5 ** (d / 120)
            self.contra *= 0.5 ** (d / 120)
        self.dia = dia
        self.reciente.avanzar(dia)
        self.largo.avanzar(dia)

    def aprender(self, g):
        """Suma a la memoria un game ya jugado."""
        idx = g["campeon"].map(self.id).to_numpy()
        pick = (g["tipo"] == "pick").to_numpy()
        eq = g["equipo_id"].to_numpy()
        libre = np.ones(self.n)
        libre[idx[~pick]] = 0
        libre[[self.id[c] for c in bloqueados(g["bloqueados"].iloc[0]) if c in self.id]] = 0
        for m in (self.reciente, self.largo, self._al_dia(self.liga, g["liga"].iloc[0])):
            m.pick[idx[pick]] += 1
            m.ban[idx[~pick]] += 1
            m.libre += libre
            m.games += 1
        for e in np.unique(eq):
            m = self._al_dia(self.equipo, e)
            m.pick[idx[pick & (eq == e)]] += 1
            m.ban[idx[~pick & (eq == e)]] += 1
            m.games += 1
        for t, i in enumerate(idx, 1):
            self.fases[fase(t), i] += 1
        a, b = (idx[pick & (eq == e)] for e in np.unique(eq))
        for x in (a, b):
            self.juntos[np.ix_(x, x)] += 1
        self.contra[np.ix_(a, b)] += 1
        self.contra[np.ix_(b, a)] += 1

    def _al_dia(self, grupo, clave):
        m = grupo[clave]
        if m.dia != self.dia:
            m.avanzar(self.dia)
        return m

    def _afinidad(self, matriz, por_game):
        """>0: salen juntos más de lo esperado por azar. <0: menos, por ejemplo
        porque ocupan el mismo rol. El +1 evita conclusiones con pocos datos."""
        p = self.largo_pick
        esperado = np.outer(p, p) * por_game
        return np.log((matriz + 1) / (esperado + 1))

    def preparar_dia(self):
        """Cálculos que valen para todos los games del día."""
        total = self.juntos.trace() / 10  # games en memoria: 10 picks por game
        self.largo_pick = self.juntos.diagonal() / max(total, 1)
        self.af = self._afinidad(self.juntos, total / 2)
        self.co = self._afinidad(self.contra, total / 2)

    def turnos(self, g, previos):
        """Genera (tipo, candidatos, matriz, índice del elegido) para cada turno.

        `previos` son los games anteriores de la misma serie.
        """
        idx = g["campeon"].map(self.id).to_numpy()
        tipos, equipos = g["tipo"].to_numpy(), g["equipo_id"].to_numpy()
        rivales, abre = g["rival_id"].to_numpy(), g["abre"].to_numpy()
        azul = (g["lado"] == "blue").to_numpy()
        numero, fearless = g["game"].iloc[0], g["fearless"].iloc[0]
        liga = self._al_dia(self.liga, g["liga"].iloc[0])

        serie = {(e, t): np.zeros(self.n) for e in set(equipos) for t in ("pick", "ban")}
        for p in previos:
            for i, e, t in zip(p["campeon"].map(self.id), p["equipo_id"], p["tipo"]):
                serie[e, t][i] += 1

        libre = np.ones(self.n, bool)
        libre[[self.id[c] for c in bloqueados(g["bloqueados"].iloc[0]) if c in self.id]] = False
        r, l = self.reciente, self.largo
        fijas = np.column_stack([
            r.tasa("pick"), l.tasa("pick"), l.pick / (l.libre + 3), r.tasa("ban"), l.tasa("ban"),
        ])
        por_liga = np.column_stack([liga.tasa("pick", 3), liga.tasa("ban", 3)])
        por_equipo = {e: np.column_stack([self._al_dia(self.equipo, e).tasa("pick", 3),
                                          self._al_dia(self.equipo, e).tasa("ban", 3)])
                      for e in set(equipos)}
        elegidos = {e: [] for e in set(equipos)}

        for k, i in enumerate(idx):
            e, rival, tipo = equipos[k], rivales[k], tipos[k]
            libre[i] = True
            cand = np.flatnonzero(libre)
            f = self.fases[fase(k + 1)]
            x = np.zeros((len(cand), len(COLUMNAS)), np.float32)
            x[:, 0:5] = fijas[cand]
            x[:, 5] = f[cand] / (f[cand].sum() + 1)
            x[:, 6:8] = por_liga[cand]
            x[:, 8:10] = por_equipo[e][cand]
            x[:, 10:12] = por_equipo[rival][cand]
            # En un ban interesa qué le sirve al rival, así que se mira su equipo
            propio, otro = (e, rival) if tipo == "pick" else (rival, e)
            if elegidos[propio]:
                a = self.af[np.ix_(cand, elegidos[propio])]
                x[:, 12], x[:, 13] = a.mean(1), a.min(1)
            if elegidos[otro]:
                a = self.co[np.ix_(cand, elegidos[otro])]
                x[:, 14], x[:, 15] = a.mean(1), a.max(1)
            x[:, 16], x[:, 17] = serie[e, "ban"][cand], serie[rival, "ban"][cand]
            x[:, 18], x[:, 19] = serie[e, "pick"][cand], serie[rival, "pick"][cand]
            x[:, 20] = (-x[:, 0]).argsort(kind="stable").argsort()
            x[:, 21] = (-x[:, 3]).argsort(kind="stable").argsort()
            x[:, 22:] = (k + 1, abre[k], azul[k], numero, fearless)
            yield tipo, cand, x, int(np.searchsorted(cand, i))
            libre[i] = False
            if tipo == "pick":
                elegidos[e].append(i)


def construir(df, desde, completo_desde, negativos=20, semilla=0, constructor=Constructor):
    """Recorre los games en orden y arma los ejemplos.

    Antes de `completo_desde` (entrenamiento) guarda al elegido y algunos no
    elegidos al azar, para que entre en memoria. Después guarda todos.
    """
    azar = np.random.default_rng(semilla)
    c = constructor(sorted(df["campeon"].unique()))
    salida = {t: {"x": [], "y": [], "info": []} for t in ("pick", "ban")}
    for dia, del_dia in df.groupby("dia", sort=True):
        c.avanzar(dia)
        juegos = [g for _, g in del_dia.groupby("game_id", sort=False)]
        if dia >= desde:
            c.preparar_dia()
            previos = defaultdict(list)
            for g in juegos:
                sid = g["series_id"].iloc[0]
                for k, (tipo, cand, x, real) in enumerate(c.turnos(g, previos[sid]), 1):
                    y = np.zeros(len(cand), np.int8)
                    y[real] = 1
                    if dia < completo_desde:
                        otros = np.delete(np.arange(len(cand)), real)
                        usar = np.append(azar.choice(otros, min(negativos, len(otros)), False), real)
                        x, y = x[usar], y[usar]
                    s = salida[tipo]
                    s["x"].append(x)
                    s["y"].append(y)
                    s["info"].append((sid, g["game_id"].iloc[0], k, dia, len(y)))
                previos[sid].append(g)
        # Recién al terminar el día se aprende de sus games
        for g in juegos:
            c.aprender(g)
    return salida

"""Describe el draft de cada equipo: duplas, prioridad y estilo.

Uso: python src/plan.py   comprueba si la clasificación de estilos capta algo real

No usa el modelo ni predice nada: cuenta lo que se ve en los picks. No sabe qué
planeó el equipo de verdad, por eso habla del draft y no de las intenciones.

- Roles: GRID no dice en qué posición juega cada uno, así que se deducen (ver `Roles`).
- Duplas y prioridad: salen de contar partidos.
- Estilo: sale de ESTILOS, una clasificación hecha a mano. Es una opinión, no un dato,
  y describe a los campeones: `comprobar` muestra que casi todos los estilos aparecen
  tan seguido como en drafts mezclados al azar.
"""
from collections import Counter
from itertools import combinations, permutations

import numpy as np
import pandas as pd

ROLES = ["top", "jungla", "mid", "tirador", "soporte"]
# Campeones con un puesto indiscutido: son el punto de partida para deducir el resto
ANCLAS = {
    "top": ["K'Sante", "Gnar", "Renekton", "Sion", "Ornn", "Jax"],
    "jungla": ["Xin Zhao", "Vi", "Sejuani", "Lee Sin", "Nocturne", "Viego"],
    "mid": ["Azir", "Orianna", "Syndra", "Ahri", "Viktor"],
    "tirador": ["Jhin", "Kai'Sa", "Xayah", "Aphelios", "Jinx"],
    "soporte": ["Nautilus", "Rell", "Alistar", "Braum", "Thresh"],
}

# Clasificación a mano. Un campeón puede estar en más de un estilo, o en ninguno.
ESTILOS = {
    "pelea": {
        "texto": "pelear los cinco juntos",
        "campeones": [
            "Alistar", "Amumu", "Annie", "Aurelion Sol", "Azir", "Diana", "Fiddlesticks", "Galio",
            "Gnar", "Gragas", "Hecarim", "Illaoi", "Jarvan IV", "Karthus", "Kennen", "Leona",
            "Lillia", "Lissandra", "Malphite", "Maokai", "Miss Fortune", "Nautilus", "Neeko",
            "Nilah", "Nunu & Willump", "Orianna", "Ornn", "Rakan", "Rell", "Rumble", "Samira",
            "Sejuani", "Seraphine", "Sett", "Sion", "Skarner", "Smolder", "Sona", "Swain",
            "Viktor", "Vladimir", "Volibear", "Wukong", "Xin Zhao", "Yasuo", "Yone", "Zaahen",
            "Zac", "Cassiopeia", "Ryze", "Sivir", "Rammus", "Cho'Gath", "Dr. Mundo"],
    },
    "proteger": {
        "texto": "proteger a su tirador",
        "tiradores": ["Aphelios", "Jinx", "Kai'Sa", "Kog'Maw", "Sivir", "Smolder", "Twitch", "Vayne",
                      "Xayah", "Yunara", "Zeri"],
        "protectores": ["Braum", "Ivern", "Janna", "Karma", "Lulu", "Milio", "Nami", "Renata Glasc",
                        "Seraphine", "Sona", "Soraka", "Tahm Kench", "Taric", "Yuumi", "Zilean"],
    },
    "atrapar": {
        "texto": "atrapar o saltar sobre un rival aislado",
        "campeones": [
            "Ahri", "Akali", "Ashe", "Bard", "Blitzcrank", "Camille", "Diana", "Ekko", "Elise",
            "Evelynn", "Fizz", "Kassadin", "Kayn", "Kha'Zix", "Kled", "LeBlanc", "Lee Sin",
            "Lissandra", "Locke", "Morgana", "Naafiri", "Nautilus", "Nocturne", "Pantheon", "Pyke",
            "Qiyana", "Rek'Sai", "Rengar", "Shaco", "Skarner", "Sylas", "Syndra", "Taliyah", "Talon",
            "Thresh", "Twisted Fate", "Vex", "Vi", "Viego", "Warwick", "Zed", "Zoe", "Veigar",
            "Malzahar", "Leona", "Irelia"],
    },
    "desgaste": {
        "texto": "desgastar de lejos antes de pelear",
        "campeones": [
            "Caitlyn", "Corki", "Ezreal", "Hwei", "Jayce", "Jhin", "Karma", "Lux", "Mel", "Nidalee",
            "Senna", "Varus", "Vel'Koz", "Xerath", "Ziggs", "Zoe", "Zyra", "Brand", "Heimerdinger",
            "Ashe", "Anivia", "Seraphine"],
    },
    "dividir": {
        "texto": "dividir el mapa por los costados",
        "campeones": [
            "Camille", "Fiora", "Gangplank", "Gwen", "Illaoi", "Jax", "Nasus", "Olaf", "Quinn",
            "Sion", "Trundle", "Tryndamere", "Twisted Fate", "Udyr", "Yorick", "Garen", "Shen",
            "Kayle", "Singed", "Riven", "Irelia", "Ambessa", "Renekton"],
    },
}
MINIMO_ESTILO = 3      # campeones que tienen que coincidir para nombrar un estilo
GAMES_DUPLA = 10       # games juntos en el año para llamarlos dupla
PARTE_DUPLA = 0.25     # y en qué parte de los games de uno de los dos aparece el otro
SEGURO = 0.8           # certeza mínima sobre los puestos para hablar de prioridad
FASE_1 = 3             # picks de cada equipo antes de la segunda tanda de bans


class Roles:
    """Deduce la posición habitual de cada campeón.

    Cada equipo tiene exactamente un jugador por puesto, y cada jugador y cada campeón
    repiten bastante el suyo. Se parte de las ANCLAS y se repasa todo varias veces: los
    campeones conocidos ubican a los jugadores, y los jugadores al resto de los campeones.
    """

    def __init__(self, tabla, vueltas=12):
        t = tabla[tabla.groupby(["game_id", "equipo_id"])["campeon"].transform("size") == 5]
        t = t.sort_values(["game_id", "equipo_id"], kind="stable")
        self.campeones = pd.Index(sorted(t["campeon"].unique()))
        self.jugadores = pd.Index(sorted(t["jugador_id"].unique()))
        c = self.campeones.get_indexer(t["campeon"]).reshape(-1, 5)
        j = self.jugadores.get_indexer(t["jugador_id"]).reshape(-1, 5)
        self.de_campeon = np.full((len(self.campeones), 5), 0.2)
        self.de_jugador = np.full((len(self.jugadores), 5), 0.2)
        for r, nombres in ANCLAS.items():
            for n in set(nombres) & set(self.campeones):
                self.de_campeon[self.campeones.get_loc(n)] = 0.02 + 0.9 * np.eye(5)[ROLES.index(r)]
        repartos = np.array(list(permutations(range(5))))  # las 120 formas de repartir puestos
        for _ in range(vueltas):
            log = np.log(self.de_campeon[c]) + np.log(self.de_jugador[j])
            s = log[:, np.arange(5), repartos].sum(2)
            peso = np.exp(s - s.max(1, keepdims=True))
            peso /= peso.sum(1, keepdims=True)
            chance = np.stack([peso @ (repartos == r) for r in range(5)], axis=2)
            for matriz, ids in ((self.de_campeon, c), (self.de_jugador, j)):
                matriz[:] = 0.1
                np.add.at(matriz, ids.ravel(), chance.reshape(-1, 5))
                matriz /= matriz.sum(1, keepdims=True)

    def puestos(self, campeon, minimo=0.15):
        """Puestos en los que se lo juega de verdad, del más al menos común."""
        p = self.de_campeon[self.campeones.get_loc(campeon)]
        return [ROLES[r] for r in (-p).argsort(kind="stable") if p[r] >= minimo]

    def ordenar(self, jugadores):
        """Los 5 titulares en el orden de ROLES."""
        p = np.array([self.de_jugador[self.jugadores.get_loc(j)] for j in jugadores])
        repartos = np.array(list(permutations(range(5))))
        mejor = repartos[p[repartos, np.arange(5)].prod(1).argmax()]
        return [jugadores[k] for k in mejor]

    def repartir(self, campeones, fijos=None):
        """Puesto más probable de cada campeón, sin repetir, y qué tan seguro es.

        `fijos` son los puestos que la persona corrigió a mano: esos no se discuten.
        """
        p = np.array([self.de_campeon[self.campeones.get_loc(c)] if c in self.campeones
                      else np.full(5, 0.2) for c in campeones])
        repartos = np.array(list(permutations(range(5), len(campeones))))
        for k, c in enumerate(campeones):
            if c in (fijos or {}):
                repartos = repartos[repartos[:, k] == ROLES.index(fijos[c])]
        if not len(repartos):
            raise ValueError("Hay dos campeones en la misma posición")
        peso = p[np.arange(len(campeones)), repartos].prod(1)
        mejor = repartos[peso.argmax()]
        seguro = [peso[repartos[:, k] == r].sum() / peso.sum() for k, r in enumerate(mejor)]
        return [ROLES[r] for r in mejor], seguro


def enumerar(nombres):
    nombres = list(nombres)
    return nombres[0] if len(nombres) == 1 else ", ".join(nombres[:-1]) + " y " + nombres[-1]


def estilos(picks):
    """Estilos que marcan los picks, del más al menos marcado."""
    salida = []
    for nombre, e in ESTILOS.items():
        if nombre == "proteger":
            # Es un plan de a dos: alcanza con un tirador y alguien que lo cuide
            grupos = [[c for c in picks if c in e[g]] for g in ("tiradores", "protectores")]
            if all(grupos):
                quienes = [c for c in picks if c in grupos[0] + grupos[1]]
                salida.append((len(quienes) + 1, nombre, quienes))
        else:
            quienes = [c for c in picks if c in e["campeones"]]
            if len(quienes) >= MINIMO_ESTILO:
                salida.append((len(quienes), nombre, quienes))
    # Se nombra solo el más marcado, o los que empatan
    return [(n, q) for k, n, q in salida if k == max(salida)[0]]


class Planes:
    """Conteos del último año para describir los picks de un equipo."""

    def __init__(self, pasado, tabla, roles=None):
        self.anio = pasado["dia"].max().year
        self.roles = roles or Roles(tabla[tabla["game_id"].isin(set(pasado["game_id"]))])
        p = pasado[(pasado["dia"].dt.year == self.anio) & (pasado["tipo"] == "pick")]
        self.games, self.juntos, self.del_equipo = Counter(), Counter(), Counter()
        self.primeros, self.planteles = Counter(), []
        for (_, e), picks in p.groupby(["game_id", "equipo_id"], sort=False)["campeon"]:
            picks = list(picks)
            self.planteles.append(picks)
            self.games.update(picks)
            for par in combinations(picks, 2):
                self.juntos[frozenset(par)] += 1
                self.del_equipo[e, frozenset(par)] += 1
            self.primeros[self._prioridad(picks)[0]] += 1
        self.total = len(self.planteles)

    def _prioridad(self, picks, fijos=None):
        """Qué hizo con la botlane en sus tres primeros picks, y qué puestos cubrió."""
        puestos, seguro = self.roles.repartir(picks[:FASE_1], fijos)
        if min(seguro) < SEGURO:
            return None, puestos  # algún campeón se juega en varios puestos
        n = len({"tirador", "soporte"} & set(puestos))
        return ["Dejó la botlane para el final", None, "Aseguró la botlane primero"][n], puestos

    def duplas(self, picks):
        salida = []
        for par in combinations(picks, 2):
            n = self.juntos[frozenset(par)]
            if n < GAMES_DUPLA:
                continue
            a, b = sorted(par, key=lambda c: self.games[c])  # `a` es el que menos se juega
            azar = self.games[a] * self.games[b] / self.total
            if n / self.games[a] >= PARTE_DUPLA and n >= 1.5 * azar:
                salida.append((n / self.games[a], n, a, b))
        return sorted(salida, reverse=True)

    def describir(self, equipo, nombre, picks, fijos=None):
        """Líneas con título, texto y detalle para mostrar en la página."""
        lineas = []
        usados = set()
        for parte, n, a, b in self.duplas(picks):
            if {a, b} & usados:
                continue  # cada campeón aparece en una sola dupla, la más fuerte
            usados |= {a, b}
            propio = self.del_equipo[equipo, frozenset((a, b))]
            detalle = (f"{b} estuvo en {n} de los {self.games[a]} games de {a} "
                       f"en {self.anio} ({100 * parte:.0f} %).")
            if propio:
                detalle += f" {nombre} los juntó {'1 vez' if propio == 1 else f'{propio} veces'}."
            puestos, _ = self.roles.repartir([a, b])
            par = " + ".join(c for _, c in sorted(zip(map(ROLES.index, puestos), (a, b))))
            lineas.append({"tipo": "Dupla", "texto": par, "detalle": detalle})
        if len(picks) >= FASE_1:
            texto, puestos = self._prioridad(picks, fijos)
            if texto:
                lineas.append({"tipo": "Prioridad", "texto": texto, "detalle":
                               f"Sus 3 primeros picks: {enumerar(sorted(puestos, key=ROLES.index))}. "
                               f"Pasa en el {100 * self.primeros[texto] / self.total:.0f} % de los drafts."})
        marcados = estilos(picks)
        if marcados:
            texto = "campeones para " + " o ".join(ESTILOS[n]["texto"] for n, _ in marcados[:2])
            quienes = [c for c in picks if any(c in q for _, q in marcados[:2])]
            lineas.append({"tipo": "Estilo", "texto": texto[0].upper() + texto[1:],
                           "detalle": f"Sirven para eso {enumerar(quienes)}, según una clasificación hecha a mano."})
        return lineas


def comprobar(planes, df, mezclas=20):
    """¿Los campeones de un mismo estilo se eligen juntos más que por azar?

    Se compara con drafts mezclados: a cada equipo se le cambia el campeón de cada puesto
    por el de otro equipo del mismo mes. Así el azar respeta el puesto y la moda.
    """
    p = df[(df["dia"].dt.year == planes.anio) & (df["tipo"] == "pick")]
    mes = p.groupby(["game_id", "equipo_id"], sort=False)["dia"].first().dt.month.to_numpy()
    grilla = []
    for picks in planes.planteles:
        puestos, _ = planes.roles.repartir(picks)
        grilla.append([picks[puestos.index(r)] for r in ROLES])
    grilla = np.array(grilla, dtype=object)

    def medir(drafts):
        c = Counter(n for picks in drafts for n, _ in estilos(list(picks)))
        return np.array([c[n] for n in ESTILOS]) / len(drafts) * 100

    azar, mezclados = np.random.default_rng(0), []
    for _ in range(mezclas):
        m = grilla.copy()
        for k in np.unique(mes):
            filas = np.flatnonzero(mes == k)
            for r in range(5):
                m[filas, r] = grilla[azar.permutation(filas), r]
        mezclados.append(medir(m))
    real, mezclados = medir(grilla), np.array(mezclados)
    print(f"{len(grilla)} drafts de equipo de {planes.anio}: % con cada estilo")
    for i, n in enumerate(ESTILOS):
        print(f"  {n:9} real {real[i]:5.1f}   al azar {mezclados[:, i].mean():5.1f} "
              f"(de {mezclados[:, i].min():.1f} a {mezclados[:, i].max():.1f})")


if __name__ == "__main__":
    from baseline import cargar
    from jugadores import TABLA
    todo = cargar()
    comprobar(Planes(todo, pd.read_parquet(TABLA)), todo)

"""Variante del modelo que además mira qué campeones usa cada jugador.

Uso:
  python src/jugadores.py tabla     arma data/processed/jugadores.parquet
  python src/jugadores.py validar   compara con y sin jugadores en junio y julio de 2026
  python src/jugadores.py test      hace la misma comparación desde agosto

Supone que los 5 titulares se conocen antes del draft. Qué jugador usó cada campeón
en el game que se predice NO se usa: en ese momento no se sabe con certeza.
"""
import json
import sys
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from baseline import INICIO_TEST, INICIO_VALIDACION, TOPS, cargar, resumen
from cliente import RAIZ
from features import COLUMNAS, Constructor, construir
from modelo import CALENTAMIENTO, ELEGIDA, entrenar, intervalo, medir, separar

TABLA = RAIZ / "data" / "processed" / "jugadores.parquet"
NUEVAS = [
    "jugador_max", "jugador_max_reciente", "jugador_games",  # el que más lo usa del equipo
    "jugador_libre_max", "jugador_libre_suma",               # contando quién falta elegir
    "jugador_rival_max",
]
VIDAS = (180, 30)  # días en que un game pasa a pesar la mitad: historial y actualidad


def armar_tabla():
    filas = []
    for archivo in (RAIZ / "data" / "raw" / "series").glob("*.json"):
        for g in json.loads(archivo.read_text(encoding="utf-8"))["games"]:
            for t in g["teams"]:
                filas += [(g["id"], t["id"], p["id"], p["name"], p["character"]["name"])
                          for p in t["players"] if p.get("character")]
    t = pd.DataFrame(filas, columns=["game_id", "equipo_id", "jugador_id", "jugador", "campeon"])
    t.to_parquet(TABLA, index=False)
    por_equipo = t.groupby(["game_id", "equipo_id"]).size()
    print(f"{len(t)} filas, {t['jugador_id'].nunique()} jugadores, "
          f"{(por_equipo == 5).mean() * 100:.1f} % de los equipos con 5 jugadores")


class ConJugadores(Constructor):
    """Agrega las columnas NUEVAS a la derecha de las originales."""

    def __init__(self, campeones, tabla):
        super().__init__(campeones)
        self.planteles = defaultdict(lambda: defaultdict(list))
        for f in tabla.itertuples():
            self.planteles[f.game_id][f.equipo_id].append((f.jugador_id, self.id.get(f.campeon)))
        # Por jugador: conteo de cada campeón, games y último día visto, para cada vida
        self.conteo = [defaultdict(lambda: np.zeros(self.n)) for _ in VIDAS]
        self.visto = {}

    def _factor(self, jugador, vida):
        return 0.5 ** ((self.dia - self.visto[jugador]).days / vida)

    def _conteo(self, jugador, v):
        if jugador not in self.visto:
            return np.zeros(self.n)
        return self.conteo[v][jugador] * self._factor(jugador, VIDAS[v])

    def aprender(self, g):
        super().aprender(g)
        for plantel in self.planteles[g["game_id"].iloc[0]].values():
            for jugador, campeon in plantel:
                if campeon is None:
                    continue
                for v in range(len(VIDAS)):
                    self.conteo[v][jugador] = self._conteo(jugador, v)
                    self.conteo[v][jugador][campeon] += 1
                self.visto[jugador] = self.dia

    def _historial(self, game_id, equipo):
        """Matrices jugador x campeón: qué parte de sus games jugó con cada uno."""
        ids = [j for j, _ in self.planteles[game_id][equipo]]
        if not ids:
            return [np.zeros((1, self.n))] * 3
        largo, corto = (np.array([self._conteo(j, v) for j in ids]) for v in range(2))
        # El +3 evita que un jugador con un solo game parezca un especialista
        return [largo / (largo.sum(1, keepdims=True) + 3),
                corto / (corto.sum(1, keepdims=True) + 3), largo]

    def turnos(self, g, previos):
        gid = g["game_id"].iloc[0]
        historial = {e: self._historial(gid, e) for e in g["equipo_id"].unique()}
        libres = {e: np.ones(len(h[0])) for e, h in historial.items()}
        datos = zip(super().turnos(g, previos), g["equipo_id"], g["rival_id"],
                    g["campeon"].map(self.id))
        for (tipo, cand, x, real), e, rival, elegido in datos:
            # En un ban interesa a qué jugador rival se le saca el campeón
            propio, otro = (e, rival) if tipo == "pick" else (rival, e)
            parte, reciente, games = (h[:, cand] for h in historial[propio])
            disponible = parte * libres[propio][:, None]
            nuevas = np.column_stack([
                parte.max(0), reciente.max(0), games.max(0),
                disponible.max(0), disponible.sum(0),
                historial[otro][0][:, cand].max(0),
            ]).astype(np.float32)
            yield tipo, cand, np.hstack([x, nuevas]), real
            if tipo == "pick":
                # Quién lo va a jugar no se sabe: se reparte según el historial
                peso = historial[e][0][:, elegido] + 0.01
                libres[e] = libres[e] * (1 - peso / peso.sum())


def comparar(df, corte, guardar=False):
    """Entrena con y sin jugadores, con los mismos ejemplos, y mide desde `corte`."""
    tabla = pd.read_parquet(TABLA)
    datos = construir(df, CALENTAMIENTO, corte, constructor=lambda c: ConJugadores(c, tabla))
    modelos = {}
    for tipo in ("pick", "ban"):
        train, prueba = separar(datos.pop(tipo), corte)
        n = len(COLUMNAS)
        recorte = [{**d, "x": [x[:, :n] for x in d["x"]]} for d in (train, prueba)]
        sin = medir(entrenar(recorte[0], ELEGIDA[tipo]), recorte[1], tipo)
        modelos[tipo] = entrenar(train, ELEGIDA[tipo])
        con = medir(modelos[tipo], prueba, tipo)
        print(f"\n{tipo}: {con['game_id'].nunique()} games")
        print("  sin jugadores", resumen(sin).loc[tipo].to_dict())
        print("  con jugadores", resumen(con).loc[tipo].to_dict())
        for k in TOPS:
            print(f"  cambio top-{k}, rango 95 %: {intervalo(sin, con, k).tolist()} puntos", flush=True)
    if guardar:
        joblib.dump({"modelos": modelos, "columnas": COLUMNAS + NUEVAS},
                    RAIZ / "modelos" / "modelo_jugadores.joblib")


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) == 2 else ""
    if accion == "tabla":
        armar_tabla()
    elif accion == "validar":
        todo = cargar()
        comparar(todo[todo["dia"] < INICIO_TEST], INICIO_VALIDACION)
    elif accion == "test":
        comparar(cargar(), INICIO_TEST, guardar=True)
    else:
        raise SystemExit(__doc__)

"""Variante del modelo que además sabe qué posiciones le faltan cubrir a cada equipo.

Uso, SOLO con el permiso de GRID para entrenar (cláusula 8.3 de sus términos):
  python src/posiciones.py validar --con-permiso   compara con y sin posiciones en junio y julio de 2026

Todavía no se entrenó. El código está probado con drafts inventados (tests/test_posiciones.py)
y qué resultado alcanza para adoptarla está escrito de antemano en docs/proximo_modelo.md.

La idea: hoy el modelo descubre los puestos de rebote, porque dos junglas casi nunca salen
juntos. Acá se le dice directo: "a este equipo le falta mid, y este campeón es mid".
"""
import sys
from itertools import permutations

import numpy as np
import pandas as pd

from baseline import INICIO_TEST, INICIO_VALIDACION, TOPS, cargar, resumen
from features import COLUMNAS, construir
from jugadores import NUEVAS, TABLA, ConJugadores
from modelo import CALENTAMIENTO, ELEGIDA, entrenar, intervalo, medir, separar
from plan import Roles

POSICIONES = [
    "puesto_libre",  # chance de que el campeón vaya a una posición que todavía falta
    "puesto_flex",   # qué parte de sus games jugó fuera de su posición principal
]
GAMES_MINIMOS = 50  # con menos historia no se pueden deducir las posiciones


def puestos_libres(p):
    """Chance de que cada una de las 5 posiciones siga sin cubrir.

    `p` tiene una fila por campeón elegido, con su chance de ir a cada posición. Se pesan
    todos los repartos sin repetir: con un flex, dos posiciones quedan a medias.
    """
    if not len(p):
        return np.ones(5)
    repartos = np.array(list(permutations(range(5), len(p))))
    peso = p[np.arange(len(p)), repartos].prod(1)
    usado = np.array([peso[(repartos == r).any(1)].sum() for r in range(5)])
    return 1 - usado / peso.sum()


class ConPosiciones(ConJugadores):
    """Agrega las columnas de POSICIONES a la derecha de las de jugadores.

    Las posiciones de cada campeón se vuelven a deducir una vez por mes, usando solo games de
    días anteriores: con la tabla entera, el modelo se enteraría de costumbres del futuro.
    """

    def __init__(self, campeones, tabla, dias):
        super().__init__(campeones, tabla)
        self.tabla, self.dias = tabla, tabla["game_id"].map(dias)
        self.nombres = list(campeones)
        self.puesto = np.full((self.n, 5), 0.2)  # sin datos, cualquier posición es posible

    def avanzar(self, dia):
        nuevo_mes = self.dia is None or (dia.year, dia.month) != (self.dia.year, self.dia.month)
        super().avanzar(dia)
        if nuevo_mes:
            pasado = self.tabla[(self.dias < dia).to_numpy()]
            if pasado["game_id"].nunique() >= GAMES_MINIMOS:
                roles = Roles(pasado)
                self.puesto = np.full((self.n, 5), 0.2)
                for k, c in enumerate(self.nombres):
                    if c in roles.campeones:
                        self.puesto[k] = roles.de_campeon[roles.campeones.get_loc(c)]

    def turnos(self, g, previos):
        elegidos = {e: [] for e in g["equipo_id"].unique()}
        datos = zip(super().turnos(g, previos), g["equipo_id"], g["rival_id"], g["campeon"].map(self.id))
        for (tipo, cand, x, real), e, rival, elegido in datos:
            # En un ban interesa qué le falta al rival
            propio = e if tipo == "pick" else rival
            p = self.puesto[cand]
            nuevas = np.column_stack([p @ puestos_libres(self.puesto[elegidos[propio]]), 1 - p.max(1)])
            yield tipo, cand, np.hstack([x, nuevas.astype(np.float32)]), real
            if tipo == "pick":
                elegidos[e].append(elegido)


def validar():
    """Entrena con y sin posiciones, con los mismos ejemplos. El período de test ni se carga."""
    df = cargar()
    df = df[df["dia"] < INICIO_TEST]
    tabla = pd.read_parquet(TABLA)
    dias = df.drop_duplicates("game_id").set_index("game_id")["dia"]
    datos = construir(df, CALENTAMIENTO, INICIO_VALIDACION, constructor=lambda c: ConPosiciones(c, tabla, dias))
    n = len(COLUMNAS + NUEVAS)
    for tipo in ("pick", "ban"):
        train, prueba = separar(datos.pop(tipo), INICIO_VALIDACION)
        sin_train, sin_prueba = ({**d, "x": [x[:, :n] for x in d["x"]]} for d in (train, prueba))
        sin = medir(entrenar(sin_train, ELEGIDA[tipo]), sin_prueba, tipo)
        con = medir(entrenar(train, ELEGIDA[tipo]), prueba, tipo)
        print(f"\n{tipo}: {con['game_id'].nunique()} games")
        print("  sin posiciones", resumen(sin).loc[tipo].to_dict())
        print("  con posiciones", resumen(con).loc[tipo].to_dict())
        for k in TOPS:
            print(f"  cambio top-{k}, rango 95 %: {intervalo(sin, con, k).tolist()} puntos", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["validar"]:
        raise SystemExit("Esto entrena un modelo con datos de GRID, que pide permiso escrito (cláusula 8.3).\n"
                         "Cuando lo tengas: python src/posiciones.py validar --con-permiso")
    if sys.argv[1:] != ["validar", "--con-permiso"]:
        raise SystemExit(__doc__)
    validar()

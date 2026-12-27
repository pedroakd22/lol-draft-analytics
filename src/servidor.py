"""Página local para cargar un draft y ver el top-5 del modelo en cada turno.

Uso: python src/servidor.py   (después abrir http://localhost:8765)
Solo se puede entrar desde esta computadora. No usa la API ni la key.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import islice
from pathlib import Path

import joblib
import pandas as pd

from baseline import cargar
from calibrar import probabilidades
from cliente import RAIZ
from jugadores import TABLA, ConJugadores
from probar_draft import ORDEN_EQUIPOS, ORDEN_TIPOS

PUERTO = 8765
PAGINA = Path(__file__).with_name("pagina.html")
MODELO = RAIZ / "modelos" / "modelo_jugadores.joblib"
EN_VIVO = "en vivo"  # nombre del game que se está cargando en la página


class Predictor:
    """Modelo ya entrenado más la memoria de los partidos anteriores a `dia`."""

    def __init__(self, df, dia=None):
        dia = dia or df["dia"].max() + pd.Timedelta(days=1)
        self.modelos = joblib.load(MODELO)["modelos"]
        self.campeones = sorted(df["campeon"].unique())
        tabla = pd.read_parquet(TABLA)
        self.memoria = ConJugadores(self.campeones, tabla)
        pasado = df[df["dia"] < dia]
        for d, del_dia in pasado.groupby("dia", sort=True):
            self.memoria.avanzar(d)
            for _, g in del_dia.groupby("game_id", sort=False):
                self.memoria.aprender(g)
        self.memoria.avanzar(dia)
        self.memoria.preparar_dia()

        actual = pasado[pasado["dia"] >= f"{dia.year}-01-01"]
        # Nombre más reciente de cada equipo, y su liga local más reciente
        nombres = actual.groupby("equipo_id")["equipo"].last()
        internacional = ["Worlds", "MSI", "First Stand"]
        ligas = actual[~actual["liga"].isin(internacional)].groupby("equipo_id")["liga"].last()
        # Titulares: los 5 del último game de cada equipo
        ultimo = actual.groupby("equipo_id")["game_id"].last()
        titulares = {e: [j for j, _ in self.memoria.planteles[g][e]] for e, g in ultimo.items()}
        self.equipos = sorted(
            ({"id": i, "nombre": n, "liga": ligas.get(i, "Worlds"), "titulares": titulares[i]}
             for i, n in nombres.items()),
            key=lambda e: (e["liga"], e["nombre"].lower()))
        # Jugadores del año, con su nombre y su equipo más recientes
        orden = {g: k for k, g in enumerate(actual["game_id"].unique())}
        t = tabla[tabla["game_id"].isin(orden)]
        t = t.assign(orden=t["game_id"].map(orden)).sort_values("orden", kind="stable")
        self.jugadores = sorted(
            ({"id": f.jugador_id, "nombre": f.jugador, "equipo": f.equipo_id}
             for f in t.drop_duplicates("jugador_id", keep="last").itertuples()),
            key=lambda j: j["nombre"].lower())
        self.ligas = sorted(actual["liga"].unique())
        self.hasta = pasado["dia"].max().strftime("%d/%m/%Y")

    def _tabla(self, draft, campeones, bloqueados):
        """Escribe el draft con las mismas columnas que la tabla de entrenamiento."""
        azul, rojo = draft["azul"], draft["rojo"]
        abre, otro = (azul, rojo) if draft["abre"] == "blue" else (rojo, azul)
        n = len(campeones)
        equipos = [abre if e == 1 else otro for e in ORDEN_EQUIPOS[:n]]
        return pd.DataFrame({
            "game_id": EN_VIVO, "campeon": campeones, "tipo": ORDEN_TIPOS[:n], "equipo_id": equipos,
            "rival_id": [rojo if e == azul else azul for e in equipos],
            "abre": [e == abre for e in equipos],
            "lado": ["blue" if e == azul else "red" for e in equipos],
            "game": draft["game"], "fearless": draft["fearless"],
            "liga": draft["liga"], "bloqueados": "|".join(sorted(bloqueados)),
        })

    def _validar(self, d):
        equipos = {e["id"] for e in self.equipos}
        for g in [d, *d["previos"]]:
            if g["azul"] not in equipos or g["rojo"] not in equipos or g["azul"] == g["rojo"]:
                raise ValueError("Elegí dos equipos distintos")
            if g["abre"] not in ("blue", "red"):
                raise ValueError("Falta indicar quién abre")
            c = g["campeones"]
            if len(c) != len(set(c)) or not set(c) <= set(self.campeones):
                raise ValueError("Hay un campeón repetido o desconocido")
        conocidos = {j["id"] for j in self.jugadores}
        elegidos = [*d["titulares_azul"], *d["titulares_rojo"]]
        if len(d["titulares_azul"]) != 5 or len(elegidos) != 10 or not set(elegidos) <= conocidos:
            raise ValueError("Cada equipo necesita 5 titulares")
        if len(set(elegidos)) != 10:
            raise ValueError("Hay un jugador repetido entre los titulares")
        if d["liga"] not in self.ligas or len(d["campeones"]) >= 20:
            raise ValueError("Draft inválido")
        if any(len(g["campeones"]) != 20 for g in d["previos"]):
            raise ValueError("Los games anteriores tienen que estar completos")

    def predecir(self, d):
        """Ordena los campeones disponibles para el próximo turno."""
        self._validar(d)
        base = {"game": len(d["previos"]) + 1, "fearless": bool(d["fearless"]), "liga": d["liga"]}
        previos = [self._tabla({**base, **g}, g["campeones"], ()) for g in d["previos"]]
        usados = set()
        if d["fearless"]:
            usados = {c for p in previos for c in p.loc[p["tipo"] == "pick", "campeon"]}
        hechos = d["campeones"]
        if usados & set(hechos):
            raise ValueError("Ese campeón ya se jugó en la serie")
        # La función del modelo recibe un draft entero. Los turnos que faltan se llenan
        # con campeones cualesquiera y se usa solo el próximo turno, que no los mira.
        libres = [c for c in self.campeones if c not in usados and c not in hechos]
        g = self._tabla({**d, **base}, hechos + libres[:20 - len(hechos)], usados)
        # Qué campeón usa cada titular todavía no se sabe: va vacío
        self.memoria.planteles[EN_VIVO] = {
            d["azul"]: [(j, None) for j in d["titulares_azul"]],
            d["rojo"]: [(j, None) for j in d["titulares_rojo"]]}
        turnos = self.memoria.turnos(g, previos)
        tipo, cand, x, _ = next(islice(turnos, len(hechos), None))
        p = probabilidades(self.modelos[tipo].decision_function(x))
        orden = (-p).argsort(kind="stable")
        return {"tipo": tipo, "ranking": [
            {"campeon": self.campeones[cand[k]], "chance": float(p[k])} for k in orden]}


class Pedido(BaseHTTPRequestHandler):
    predictor = None

    def _responder(self, codigo, cuerpo, tipo="application/json"):
        if not isinstance(cuerpo, bytes):
            cuerpo = json.dumps(cuerpo, ensure_ascii=False).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", f"{tipo}; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        p = self.predictor
        if self.path == "/":
            self._responder(200, PAGINA.read_bytes(), "text/html")
        elif self.path == "/api/inicio":
            self._responder(200, {
                "equipos": p.equipos, "jugadores": p.jugadores, "ligas": p.ligas, "campeones": p.campeones,
                "orden_equipos": ORDEN_EQUIPOS, "orden_tipos": ORDEN_TIPOS, "hasta": p.hasta})
        else:
            self._responder(404, {"error": "No existe"})

    def do_POST(self):
        if self.path != "/api/predecir":
            return self._responder(404, {"error": "No existe"})
        try:
            datos = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self._responder(200, self.predictor.predecir(datos))
        except (ValueError, KeyError, TypeError) as e:
            self._responder(400, {"error": str(e)})

    def log_message(self, *args):
        pass  # sin una línea por pedido


def main():
    if not (MODELO.exists() and TABLA.exists()):
        raise SystemExit("Falta el modelo: corré antes src/jugadores.py tabla y src/jugadores.py test")
    print("Cargando el modelo y los partidos...", flush=True)
    Pedido.predictor = Predictor(cargar())
    servidor = HTTPServer(("127.0.0.1", PUERTO), Pedido)
    print(f"Listo: abrí http://localhost:{PUERTO}  (Ctrl + C para cerrar)", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

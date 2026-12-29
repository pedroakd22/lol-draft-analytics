"""Página local para cargar un draft y ver el top-5 del modelo en cada turno.

Uso: python src/servidor.py   (después abrir http://localhost:8765)
Solo se puede entrar desde esta computadora. No usa la API ni la key.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd

from anio import leer_anio
from baseline import cargar
from calibrar import probabilidades
from cliente import RAIZ
from explicar import Historial, aportes, razones
from features import fase
from fichas import leer_fichas
from ganador import Fuerza, resumir_games
from jugadores import TABLA, ConJugadores
from ligas import INTERNACIONALES, fuerza_de_ligas, leer_ligas
from parches import TABLA_PARCHES, numero
from plan import ROLES, Planes
from probar_draft import ORDEN_EQUIPOS, ORDEN_TIPOS
from repeticion import SALIDA as REPETICION

PUERTO = 8765
PAGINA = Path(__file__).with_name("pagina.html")
MODELO = RAIZ / "modelos" / "modelo_jugadores.joblib"
MODELO_GANADOR = RAIZ / "modelos" / "modelo_ganador.joblib"
PARCHES = 8          # cuántos parches se pueden elegir en la página
PRIMEROS = 5         # a cuántos campeones se les explica la predicción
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
        self.historial = Historial(pasado, tabla)
        self.planes = Planes(pasado, tabla)
        self.fuerza = None  # sin el modelo de ganador, la página muestra todo lo demás
        if MODELO_GANADOR.exists():
            self.fuerza = Fuerza(joblib.load(MODELO_GANADOR), resumir_games(pasado, tabla))

        actual = pasado[pasado["dia"] >= f"{dia.year}-01-01"]
        # Nombre más reciente de cada equipo, y su liga local más reciente
        nombres = actual.groupby("equipo_id")["equipo"].last()
        ligas = actual[~actual["liga"].isin(INTERNACIONALES)].groupby("equipo_id")["liga"].last()
        # Titulares: los 5 del último game de cada equipo
        ultimo = actual.groupby("equipo_id")["game_id"].last()
        titulares = {e: self.planes.roles.ordenar([j for j, _ in self.memoria.planteles[g][e]])
                     for e, g in ultimo.items()}
        # Games ganados y jugados en el año
        finales = actual.dropna(subset=["gano"]).drop_duplicates(["game_id", "equipo_id"])
        balance = finales.groupby("equipo_id")["gano"].agg(["sum", "size"]).astype(int)
        self.anio = dia.year
        # Ligas y equipos, del más fuerte al más débil. Las ligas sin cruces quedan al final
        fuerza = fuerza_de_ligas(pasado)
        orden_liga = lambda liga: (liga in INTERNACIONALES, -fuerza.get(liga, 0), liga)
        nivel = self.fuerza.elo if self.fuerza else {i: b["sum"] / b["size"] for i, b in balance.iterrows()}
        self.equipos = sorted(
            ({"id": i, "nombre": n, "liga": ligas.get(i, "Worlds"), "titulares": titulares[i],
              "balance": balance.loc[i].tolist() if i in balance.index else [0, 0]}
             for i, n in nombres.items()),
            key=lambda e: (*orden_liga(e["liga"]), -nivel.get(e["id"], 0), e["nombre"].lower()))
        # Jugadores del año, con su nombre y su equipo más recientes
        orden = {g: k for k, g in enumerate(actual["game_id"].unique())}
        t = tabla[tabla["game_id"].isin(orden)]
        t = t.assign(orden=t["game_id"].map(orden)).sort_values("orden", kind="stable")
        self.jugadores = sorted(
            ({"id": f.jugador_id, "nombre": f.jugador, "equipo": f.equipo_id}
             for f in t.drop_duplicates("jugador_id", keep="last").itertuples()),
            key=lambda j: j["nombre"].lower())
        self.ligas = sorted(actual["liga"].unique(), key=orden_liga)
        self.hasta = pasado["dia"].max().strftime("%d/%m/%Y")
        self.puestos = {c: self.planes.roles.puestos(c) for c in self.campeones}
        self.fichas, self.comparacion, self.resumen = leer_fichas(), leer_ligas(), leer_anio()
        self.parches = self._parches(max(pasado["parche"].dropna().unique(), key=numero))

    def _parches(self, ultimo):
        """Cambios de los últimos parches. Sirven para leer el draft: el modelo no los usa."""
        if not TABLA_PARCHES.exists():
            return []
        t = pd.read_parquet(TABLA_PARCHES)
        # Riot los llama por el año (26.4) y GRID con la numeración vieja (16.4)
        return [{"nombre": f"{numero(p)[0] + 10}.{numero(p)[1]}", "visto": numero(p) <= numero(ultimo),
                 "cambios": t.loc[t["parche"] == p, ["campeon", "cambio", "detalle"]].to_dict("records")}
                for p in sorted(t["parche"].unique(), key=numero, reverse=True)[:PARCHES]]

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

    def _validar(self, d, maximo=19):
        equipos = {e["id"] for e in self.equipos}
        for g in [d, *d["previos"]]:
            if g["azul"] not in equipos or g["rojo"] not in equipos or g["azul"] == g["rojo"]:
                raise ValueError("Elegí dos equipos distintos")
            if g["abre"] not in ("blue", "red"):
                raise ValueError("Falta indicar quién abre")
            c = g["campeones"]
            if len(c) != len(set(c)) or not set(c) <= set(self.campeones):
                raise ValueError("Hay un campeón repetido o desconocido")
            if g.get("ganador") not in (None, g["azul"], g["rojo"]):
                raise ValueError("El ganador tiene que ser uno de los dos equipos")
        conocidos = {j["id"] for j in self.jugadores}
        elegidos = [*d["titulares_azul"], *d["titulares_rojo"]]
        if len(d["titulares_azul"]) != 5 or len(elegidos) != 10 or not set(elegidos) <= conocidos:
            raise ValueError("Cada equipo necesita 5 titulares")
        if len(set(elegidos)) != 10:
            raise ValueError("Hay un jugador repetido entre los titulares")
        if d["liga"] not in self.ligas or len(d["campeones"]) > maximo:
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
        ranking = [{"campeon": self.campeones[cand[k]], "chance": float(p[k])} for k in orden]
        turno = self._describir(d, g, previos, len(hechos))
        for r, a in zip(ranking, aportes(self.modelos[tipo], x[orden], PRIMEROS)):
            r["razones"] = razones(a, r["campeon"], turno(r["campeon"]), self.historial)
        return {"tipo": tipo, "ranking": ranking}

    def plan(self, d):
        """Posición de cada pick y duplas, prioridad y estilo de cada lado. No usa el modelo."""
        self._validar(d, maximo=20)
        t = self._tabla({**d, "game": 1}, d["campeones"], ())
        nombres = {e["id"]: e["nombre"] for e in self.equipos}
        fijos = d["puestos"]
        if not set(fijos.values()) <= set(ROLES):
            raise ValueError("Posición desconocida")
        salida = {}
        for lado, clave in (("blue", "azul"), ("red", "rojo")):
            picks = list(t.loc[(t["tipo"] == "pick") & (t["lado"] == lado), "campeon"])
            puestos, _ = self.planes.roles.repartir(picks, fijos) if picks else ([], [])
            salida[lado] = {"puestos": dict(zip(puestos, picks)),
                            "lineas": self.planes.describir(d[clave], nombres[d[clave]], picks, fijos)}
        return salida

    def ganador(self, d):
        """Chance de que gane el lado azul. Mira equipos, titulares y serie, no el draft."""
        self._validar(d, maximo=20)
        if not self.fuerza:
            return {"azul": None}
        ganados = [g.get("ganador") for g in d["previos"]]
        serie = ganados.count(d["azul"]) - ganados.count(d["rojo"])
        return {"azul": self.fuerza.chance_azul((d["azul"], d["titulares_azul"]),
                                                (d["rojo"], d["titulares_rojo"]), serie)}

    def _describir(self, d, g, previos, n):
        """Lo que hace falta para contar con palabras las razones del turno `n`."""
        m, f = self.memoria, g.iloc[n]
        ids = m.id
        propio, otro = ((f["equipo_id"], f["rival_id"]) if f["tipo"] == "pick"
                        else (f["rival_id"], f["equipo_id"]))
        hechos = g.iloc[:n]
        picks = {e: list(hechos.loc[(hechos["tipo"] == "pick") & (hechos["equipo_id"] == e), "campeon"])
                 for e in (propio, otro)}
        momento = m.fases[fase(n + 1)]
        serie = {(e, t): {c for p in previos for c in
                          p.loc[(p["equipo_id"] == e) & (p["tipo"] == t), "campeon"]}
                 for e in (propio, otro) for t in ("pick", "ban")}
        fijo = {
            "tipo": f["tipo"], "equipo": f["equipo_id"], "rival": f["rival_id"],
            "nombre": {e["id"]: e["nombre"] for e in self.equipos}, "serie": serie,
            "titulares": {d["azul"]: d["titulares_azul"], d["rojo"]: d["titulares_rojo"]}}
        return lambda c: {**fijo, "datos": {
            "momento_puesto": int((momento > momento[ids[c]]).sum()),
            "companeros": {x: m.af[ids[c], ids[x]] for x in picks[propio]},
            "enfrente": {x: m.co[ids[c], ids[x]] for x in picks[otro]}}}


class Pedido(BaseHTTPRequestHandler):
    predictor = None
    turno = Lock()  # los cálculos comparten la memoria del predictor: van de a uno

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
                "orden_equipos": ORDEN_EQUIPOS, "orden_tipos": ORDEN_TIPOS, "hasta": p.hasta, "anio": p.anio,
                "roles": ROLES, "puestos": p.puestos, "parches": p.parches, "fichas": p.fichas,
                "comparacion": p.comparacion, "resumen": p.resumen})
        elif self.path == "/api/partidos":  # se pide recién al abrir la pestaña: pesa 3 MB
            if REPETICION.exists():
                self._responder(200, REPETICION.read_bytes())
            else:
                self._responder(404, {"error": "Faltan los partidos: corré src/repeticion.py tabla"})
        else:
            self._responder(404, {"error": "No existe"})

    def do_POST(self):
        p = self.predictor
        accion = {"/api/predecir": p.predecir, "/api/plan": p.plan, "/api/ganador": p.ganador}.get(self.path)
        if not accion:
            return self._responder(404, {"error": "No existe"})
        try:
            datos = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with self.turno:
                respuesta = accion(datos)
            self._responder(200, respuesta)
        except (ValueError, KeyError, TypeError) as e:
            self._responder(400, {"error": str(e)})

    def log_message(self, *args):
        pass  # sin una línea por pedido


def main():
    if not (MODELO.exists() and TABLA.exists()):
        raise SystemExit("Falta el modelo: corré antes src/jugadores.py tabla y src/jugadores.py test")
    print("Cargando el modelo y los partidos...", flush=True)
    Pedido.predictor = Predictor(cargar())
    # Los navegadores a veces abren una conexión de más y no la usan. Atendiendo de a una,
    # esa conexión dejaba la página congelada.
    servidor = ThreadingHTTPServer(("127.0.0.1", PUERTO), Pedido)
    print(f"Listo: abrí http://localhost:{PUERTO}  (Ctrl + C para cerrar)", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

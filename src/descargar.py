"""Descarga el draft de cada serie del catálogo a data/raw/series/<id>.json.

Se puede cortar y volver a correr: saltea lo que ya está descargado.
Uso: python src/descargar.py [máximo de series]
"""
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from cliente import RAIZ, URL_STATE, gql

CATALOGO = RAIZ / "data" / "raw" / "catalogo.json"
CARPETA = RAIZ / "data" / "raw" / "series"
PAUSA = 60 / 170  # la API permite 180 pedidos por minuto; dejamos margen

# Campos que las series viejas no tienen: si la API los rechaza, se piden sin ellos
OPCIONALES = {"titleVersion": "titleVersion { name }"}

CONSULTA = """
query($id: ID!) {
  seriesState(id: $id) {
    id version format finished startedAt
    teams { id name score won }
    games {
      id sequenceNumber finished
      %(titleVersion)s
      teams { id name side won players { id name character { id name } } }
      draftActions {
        id type sequenceNumber
        drafter { id type }
        draftable { id type name }
      }
    }
  }
}
"""

_turno = threading.Lock()


def pedir(sid):
    campos = dict(OPCIONALES)
    while True:
        with _turno:  # espacia los pedidos aunque haya varios hilos
            time.sleep(PAUSA)
        try:
            # .get: si no hay datos de la serie, la API directamente omite el campo
            return gql(CONSULTA % campos, {"id": sid}, url=URL_STATE).get("seriesState")
        except RuntimeError as e:
            rechazados = [c for c in campos if campos[c] and re.search(rf"\b{c}\b", str(e))]
            if "only available from version" not in str(e) or not rechazados:
                raise
            for c in rechazados:
                campos[c] = ""


def descargar(sid):
    """Devuelve qué pasó con la serie; un problema en una no frena a las demás."""
    try:
        serie = pedir(sid)
    except Exception as e:
        print(f"  {sid}: {str(e)[:200]}", flush=True)
        return "error"
    if serie is None:
        return "sin datos"
    if not serie["finished"]:
        return "sin terminar"  # no se guarda, así se reintenta en otra corrida
    # Se escribe aparte y se renombra: si se corta, no queda un archivo a medias
    temporal = CARPETA / f"{sid}.tmp"
    temporal.write_text(json.dumps(serie, ensure_ascii=False), encoding="utf-8")
    temporal.replace(CARPETA / f"{sid}.json")
    return "guardada"


def main(maximo=None):
    CARPETA.mkdir(parents=True, exist_ok=True)
    ids = [s["id"] for s in json.loads(CATALOGO.read_text(encoding="utf-8"))]
    faltan = [i for i in ids if not (CARPETA / f"{i}.json").exists()][:maximo]
    print(f"{len(ids)} series en el catálogo, {len(faltan)} por descargar", flush=True)
    cuenta = Counter()
    with ThreadPoolExecutor(4) as hilos:
        for n, estado in enumerate(hilos.map(descargar, faltan), 1):
            cuenta[estado] += 1
            if n % 250 == 0:
                print(f"{n}/{len(faltan)} {dict(cuenta)}", flush=True)
    print("Listo:", dict(cuenta))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)

"""Trae series reales y comprueba si el draft sirve para predecir el próximo pick.

Uso: python src/probar_draft.py [id_de_serie ...]
"""
import json
import sys

from cliente import RAIZ
from descargar import pedir

# Orden del draft competitivo: 1 = equipo que abre, 2 = el otro
ORDEN_EQUIPOS = [1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 2, 1, 1, 2]
ORDEN_TIPOS = ["ban"] * 6 + ["pick"] * 6 + ["ban"] * 4 + ["pick"] * 4


def revisar(game, acciones):
    """Compara el draft con las reglas y con lo que se jugó de verdad."""
    # Se compara respecto de quien abre, sin asumir que siempre sea el lado azul
    primero = acciones[0]["drafter"]["id"] if acciones else None
    equipos = [1 if a["drafter"]["id"] == primero else 2 for a in acciones]
    picks = {(a["drafter"]["id"], a["draftable"]["name"])
             for a in acciones if a["type"] == "pick"}
    jugados = {(t["id"], p["character"]["name"])
               for t in game["teams"] for p in t["players"] if p.get("character")}
    return {
        "20 acciones": len(acciones) == 20,
        "numeradas 1 a 20": [int(a["sequenceNumber"]) for a in acciones] == list(range(1, 21)),
        "orden de ban/pick correcto": [a["type"] for a in acciones] == ORDEN_TIPOS,
        "turnos de equipo correctos": equipos == ORDEN_EQUIPOS,
        "picks = campeones jugados": picks == jugados,
        "tiene parche": bool((game.get("titleVersion") or {}).get("name")),
        "un solo ganador": sum(t["won"] for t in game["teams"]) == 1,
    }


def main(ids):
    for n, sid in enumerate(ids):
        serie = pedir(sid)
        if serie is None:
            print(f"\nSerie {sid}: sin datos")
            continue
        (RAIZ / "data" / "raw" / f"serie_{sid}.json").write_text(
            json.dumps(serie, indent=2, ensure_ascii=False), encoding="utf-8")
        marcador = " - ".join(f"{t['name']} {t['score']}" for t in serie["teams"])
        print(f"\n### Serie {sid} ({serie['format']}): {marcador}")

        for g in serie["games"]:
            # sequenceNumber llega como texto: sin int(), "10" quedaría antes que "2"
            acciones = sorted(g["draftActions"], key=lambda a: int(a["sequenceNumber"]))
            equipos = {t["id"]: t for t in g["teams"]}
            ganador = next((t["name"] for t in g["teams"] if t["won"]), "?")
            parche = (g.get("titleVersion") or {}).get("name")
            print(f"\nGame {g['sequenceNumber']} | parche {parche} | ganó {ganador}")
            if n == 0 and g["sequenceNumber"] == 1:  # el detalle, solo una vez
                for a in acciones:
                    t = equipos.get(a["drafter"]["id"], {})
                    print(f"  {a['sequenceNumber']:>2} {a['type']:<4} "
                          f"{t.get('side', '?'):<5} {t.get('name', '?'):<18} "
                          f"{a['draftable']['name']}")
            fallas = [k for k, ok in revisar(g, acciones).items() if not ok]
            print("  controles:", "todos OK" if not fallas else f"FALLAN {fallas}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["3012978"])

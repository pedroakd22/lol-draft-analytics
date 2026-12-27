"""Le pregunta a Series State qué tipos y campos existen (introspección).

Guarda el schema en data/raw y muestra lo relacionado con series, games y draft.
"""
import json

from cliente import RAIZ, URL_STATE, gql

CONSULTA = """
{
  __schema {
    queryType { name }
    types {
      name
      kind
      enumValues { name }
      possibleTypes { name }
      fields {
        name
        args { name type { ...T } }
        type { ...T }
      }
    }
  }
}
fragment T on __Type {
  name kind ofType { name kind ofType { name kind ofType { name kind } } }
}
"""


def nombre_tipo(t):
    """Escribe el tipo como GraphQL: [Game!]! es una lista obligatoria de Game."""
    if t["kind"] == "NON_NULL":
        return nombre_tipo(t["ofType"]) + "!"
    if t["kind"] == "LIST":
        return "[" + nombre_tipo(t["ofType"]) + "]"
    return t["name"]


def mostrar(t):
    print(f"\n== {t['name']} ({t['kind']}) ==")
    for v in t.get("enumValues") or []:
        print(" -", v["name"])
    for c in t.get("fields") or []:
        args = ", ".join(f"{a['name']}: {nombre_tipo(a['type'])}" for a in c["args"])
        print(f" - {c['name']}{f'({args})' if args else ''}: {nombre_tipo(c['type'])}")
    if t.get("possibleTypes"):
        print("   implementado por:", ", ".join(p["name"] for p in t["possibleTypes"]))


def main():
    schema = gql(CONSULTA, url=URL_STATE)["__schema"]
    destino = RAIZ / "data" / "raw" / "schema_series_state.json"
    destino.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    tipos = {t["name"]: t for t in schema["types"]}
    principales = [schema["queryType"]["name"], "SeriesState", "GameState"]
    draft = [n for n in tipos if "draft" in n.lower()]
    for n in dict.fromkeys(principales + draft):
        if n in tipos:
            mostrar(tipos[n])
        else:
            print(f"\n== {n}: no existe en este schema ==")

    print("\nCampos que mencionan draft, pick o ban:")
    for t in tipos.values():
        for c in t.get("fields") or []:
            if any(p in c["name"].lower() for p in ("draft", "pick", "ban")):
                print(f" - {t['name']}.{c['name']}: {nombre_tipo(c['type'])}")


if __name__ == "__main__":
    main()

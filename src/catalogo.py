"""Lista las series ya jugadas de Worlds y ligas mayores en data/raw/catalogo.json."""
import json
from datetime import datetime, timezone

from cliente import RAIZ, gql

DESTINO = RAIZ / "data" / "raw" / "catalogo.json"
LIGAS = ["Worlds", "MSI", "First Stand", "LCK", "LPL", "LEC", "LCS", "LTA", "LCP", "CBLOL"]
# Torneos con equipos de segunda división: se juegan con otro nivel y otro meta
EXCLUIR = ["Challengers", "Promotion", "P&R"]

CONSULTA = """
query($after: String, $filter: SeriesFilter) {
  allSeries(first: 50, after: $after, filter: $filter,
            orderBy: StartTimeScheduled, orderDirection: DESC) {
    pageInfo { hasNextPage endCursor }
    edges { node {
      id startTimeScheduled
      tournament { id name }
      teams { baseInfo { id name } }
    } }
  }
}
"""


def listar(liga, hasta):
    filtro = {
        "titleId": "3",
        "type": "ESPORTS",
        "workflowStatuses": ["PUBLISHED"],
        "startTimeScheduled": {"lte": hasta},
        "tournament": {"name": {"contains": liga}},
    }
    cursor = None
    while True:  # cada página trae un cursor que marca dónde sigue la próxima
        pagina = gql(CONSULTA, {"after": cursor, "filter": filtro})["allSeries"]
        yield from (e["node"] for e in pagina["edges"])
        if not pagina["pageInfo"]["hasNextPage"]:
            return
        cursor = pagina["pageInfo"]["endCursor"]


def main():
    hasta = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    series = {}  # por id: una serie puede coincidir con dos búsquedas
    for liga in LIGAS:
        antes = len(series)
        series.update((s["id"], s) for s in listar(liga, hasta)
                      if not any(x in s["tournament"]["name"] for x in EXCLUIR))
        print(f"{liga}: {len(series) - antes} series nuevas", flush=True)
    orden = sorted(series.values(), key=lambda s: s["startTimeScheduled"], reverse=True)
    DESTINO.write_text(json.dumps(orden, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Total: {len(orden)} series en {DESTINO.name}")


if __name__ == "__main__":
    main()

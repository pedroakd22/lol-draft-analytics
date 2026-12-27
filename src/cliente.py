"""Cliente mínimo para las APIs GraphQL de GRID."""
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
URL_CENTRAL = "https://api-op.grid.gg/central-data/graphql"
URL_STATE = "https://api-op.grid.gg/live-data-feed/series-state/graphql"

# utf-8-sig tolera la marca invisible que agregan algunos editores de Windows
load_dotenv(RAIZ / ".env", encoding="utf-8-sig")


def _api_key():
    key = os.getenv("GRID_API_KEY", "").strip()
    if not key:
        raise SystemExit("Falta la key: abrí .env y completá GRID_API_KEY=...")
    return key


def gql(query, variables=None, url=URL_CENTRAL, intentos=5):
    """Manda una consulta y devuelve `data`. Si algo falla, levanta un error claro."""
    headers = {"x-api-key": _api_key()}
    for intento in range(intentos):
        r = requests.post(
            url,
            json={"query": query, "variables": variables or {}},
            headers=headers,
            timeout=30,
        )
        # El límite de velocidad puede llegar como 429 o como error dentro del body.
        # Se busca solo en `errors`: el schema también contiene la palabra como dato.
        try:
            out = r.json()
        except ValueError:
            out = {}
        errores = out.get("errors")
        if r.status_code == 429 or "ENHANCE_YOUR_CALM" in str(errores):
            if intento < intentos - 1:
                # La API avisa en cuántos segundos libera cupo; si no lo dice,
                # backoff exponencial: 1, 2, 4, 8 s
                reset = r.headers.get("x-ratelimit-reset", "")
                time.sleep(min(int(reset) + 1, 65) if reset.isdigit() else 2**intento)
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:1000]}")
        if errores:
            raise RuntimeError(f"Error de GraphQL: {errores}")
        return out["data"]
    raise RuntimeError(f"Límite de velocidad: sin respuesta tras {intentos} intentos")

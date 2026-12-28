"""Partidos inventados para los tests: no usan datos de GRID, ni la key, ni los modelos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from probar_draft import ORDEN_EQUIPOS, ORDEN_TIPOS  # noqa: E402

CAMPEONES = [f"C{i:02}" for i in range(40)]
DIAS = 12


def armar_game(numero, dia, campeones, equipos=("A", "B"), gano_azul=True):
    """Un game con las mismas columnas que draft.parquet. Abre el primer equipo, del lado azul."""
    quien = [equipos[e - 1] for e in ORDEN_EQUIPOS]
    azul = [e == equipos[0] for e in quien]
    return pd.DataFrame({
        "series_id": f"s{numero}", "game_id": f"g{numero}", "game": 1,
        "dia": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(days=dia),
        "liga": "LCK", "turno": range(1, 21), "tipo": ORDEN_TIPOS, "equipo_id": quien,
        "rival_id": [equipos[1] if a else equipos[0] for a in azul],
        "lado": ["blue" if a else "red" for a in azul], "abre": azul,
        "campeon": campeones, "gano": [a == gano_azul for a in azul],
        "fearless": True, "bloqueados": "",
    })


@pytest.fixture
def partidos():
    """Dos games por día, con drafts al azar pero siempre los mismos."""
    azar = np.random.default_rng(0)
    return pd.concat([
        armar_game(2 * d + k, d, azar.choice(CAMPEONES, 20, replace=False), equipos,
                   gano_azul=bool(azar.integers(2)))
        for d in range(DIAS) for k, equipos in enumerate([("A", "B"), ("C", "D")])
    ], ignore_index=True)

"""Gráficos de exploración de la tabla de drafts. Se guardan en graficos/."""
import matplotlib

matplotlib.use("Agg")  # dibuja a archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import pandas as pd

from cliente import RAIZ

CARPETA = RAIZ / "graficos"
AZUL, NARANJA = "#257de0", "#f47230"
TINTA, GRIS, GRILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": TINTA, "axes.labelcolor": GRIS,
    "xtick.color": GRIS, "ytick.color": GRIS,
    "axes.edgecolor": EJE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.axisbelow": True,
    "grid.color": GRILLA, "grid.linewidth": 0.8, "savefig.dpi": 150,
})


def guardar(fig, nombre, titulo, nota):
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.015, nota, color=GRIS, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    CARPETA.mkdir(exist_ok=True)
    fig.savefig(CARPETA / nombre)
    plt.close(fig)
    print("graficos/" + nombre)


def games_por_mes(df):
    juegos = df.drop_duplicates("game_id")
    por_mes = juegos.groupby(juegos["fecha"].dt.strftime("%Y-%m")).size()
    meses = pd.period_range(por_mes.index.min(), por_mes.index.max(), freq="M").astype(str)
    por_mes = por_mes.reindex(meses, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(por_mes)), por_mes, width=0.65, color=AZUL)
    ax.set_xticks(range(0, len(por_mes), 3), [por_mes.index[i] for i in range(0, len(por_mes), 3)])
    ax.set_ylabel("Games")
    ax.grid(axis="y")
    guardar(fig, "1_games_por_mes.png", "Hay parones entre torneos",
            "Worlds, MSI, First Stand y ligas mayores. LPL solo desde 2025.")


def mas_elegidos(df):
    n = df["game_id"].nunique()
    fig, ejes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, tipo, titulo in zip(ejes, ("pick", "ban"), ("Picks", "Bans")):
        top = (df[df["tipo"] == tipo]["campeon"].value_counts().head(10) / n * 100)[::-1]
        ax.barh(top.index, top, height=0.6, color=AZUL)
        for y, v in enumerate(top):
            ax.text(v + 0.6, y, f"{v:.0f} %", va="center", fontsize=9)
        ax.set_title(titulo)
        ax.set_xlim(0, 62)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=TINTA)
    guardar(fig, "2_mas_elegidos_2026.png", "Los bans se concentran más que los picks",
            f"Porcentaje de los {n:,} games de 2026 en que aparece cada campeón.".replace(",", "."))


def cambio_del_meta(df):
    """Presencia (pick o ban) por mes de los campeones que más cambiaron."""
    mes = df["fecha"].dt.strftime("%m")
    games = df.groupby(mes)["game_id"].nunique()
    presencia = (df.groupby([mes, "campeon"]).size().unstack(fill_value=0)
                 .div(games, axis=0) * 100)
    elegidos = presencia.std().nlargest(4).index
    fig, ejes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
    for ax, c in zip(ejes, elegidos):
        ax.plot(presencia.index.astype(int), presencia[c], color=AZUL, lw=2)
        ax.set_title(c)
        ax.set_ylim(0, 100)
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xlabel("Mes")
        ax.grid(axis="y")
    ejes[0].set_ylabel("% de games (pick o ban)")
    guardar(fig, "3_cambio_del_meta_2026.png", "El meta cambia mucho en pocos meses",
            "Los 4 campeones cuya presencia más varió en 2026.")


def dificultad_por_turno(df):
    top5 = df.groupby("turno")["campeon"].apply(
        lambda s: s.value_counts(normalize=True).head(5).sum() * 100)
    tipo = df.groupby("turno")["tipo"].first()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for t, color, nombre in (("ban", NARANJA, "Ban"), ("pick", AZUL, "Pick")):
        q = top5[tipo == t]
        ax.bar(q.index, q, width=0.65, color=color, label=nombre)
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("Turno del draft")
    ax.set_ylabel("% que cubren los 5 más comunes")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper right")
    guardar(fig, "4_dificultad_por_turno_2026.png", "Los últimos turnos son los más difíciles de anticipar",
            "Qué parte de las elecciones de cada turno son uno de sus 5 campeones más comunes en 2026.")


def modelo_contra_baseline(r):
    """Top-5 por turno en el período de test."""
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, tipo, titulo in zip(ejes, ("ban", "pick"), ("Bans", "Picks")):
        q = r[r["tipo"] == tipo].groupby("turno")[["lugar_baseline", "lugar_modelo"]].agg(
            lambda s: (s <= 5).mean() * 100)
        x = range(len(q))
        ax.bar([i - 0.2 for i in x], q["lugar_baseline"], width=0.36, color=NARANJA, label="Baseline")
        ax.bar([i + 0.2 for i in x], q["lugar_modelo"], width=0.36, color=AZUL, label="Modelo")
        ax.set_xticks(list(x), q.index)
        ax.set_title(titulo)
        ax.set_xlabel("Turno del draft")
        ax.grid(axis="y")
    ejes[0].set_ylabel("% de aciertos en el top-5")
    fig.legend(*ejes[0].get_legend_handles_labels(), frameon=False, ncols=2, loc="upper right")
    guardar(fig, "5_modelo_contra_baseline.png", "El modelo contra el baseline, turno por turno",
            f"Partidos desde agosto de 2026, que el modelo no vio ({r['game_id'].nunique()} games).")


def main():
    df = pd.read_parquet(RAIZ / "data" / "processed" / "draft.parquet")
    actual = df[df["fecha"] >= "2026-01-01"]
    games_por_mes(df)
    mas_elegidos(actual)
    cambio_del_meta(actual)
    dificultad_por_turno(actual)
    resultados = RAIZ / "data" / "processed" / "resultados_test.csv"
    if resultados.exists():  # lo genera modelo.py test
        modelo_contra_baseline(pd.read_csv(resultados))


if __name__ == "__main__":
    main()

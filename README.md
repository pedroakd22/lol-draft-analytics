# lol-draft-analytics

[![Tests](https://github.com/pedroakd22/lol-draft-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/pedroakd22/lol-draft-analytics/actions/workflows/tests.yml)

**¿Se puede anticipar qué campeón va a elegir un equipo profesional de League of Legends?**
Este proyecto predice el próximo pick o ban de un draft, con datos oficiales de GRID
(Riot Open Access) y un modelo de machine learning en Python.

![Un draft de Worlds 2026 turno por turno: qué esperaba el modelo y qué eligió cada equipo](graficos/draft.gif)

*Bilibili Gaming contra T1, Worlds 2026. En cada turno, las 5 opciones del modelo y lo que salió de verdad.
El modelo se entrenó con partidos anteriores y solo usa lo que se sabía ese día. Acá acertó 13 de 20 turnos;
el promedio es 12.*

**Official Riot Esports Data powered by GRID**
· *lol-draft-analytics and any product on it are not endorsed or sponsored by Riot Games or GRID.*

### In English

**Can you predict which champion a professional League of Legends team will pick next?**
Before each game, two teams take turns banning and picking champions: 20 turns, with over 100 options
in each. This project predicts the next one, using 6,209 professional games from GRID's official API.

- **Result:** on 776 later games that the model never trained on, the real champion was among its top 5
  guesses **60%** of the time for picks and **62%** for bans. Simply suggesting the most popular champions
  gets 27% and 42%.
- **Built with:** Python, SQL (DuckDB), scikit-learn, automated tests and a small web page that runs locally.
- **Data checks:** quality controls, training only on the past, and checks that no future information leaks in.

The rest of the documentation is in Spanish.

### Por dónde empezar

| Si querés ver… | Está en |
|---|---|
| El proyecto contado paso a paso, con código y gráficos | **[Notebook](notebooks/recorrido.ipynb)** (se lee acá, sin instalar nada) |
| Qué hace el modelo, con qué datos y dónde falla | **[Ficha del modelo](docs/ficha_modelo.md)** |
| Qué sigue, con la regla escrita antes de probar | **[Próxima versión](docs/proximo_modelo.md)** |
| Qué salió mal y qué aprendí | **[Obstáculos y aprendizajes](docs/obstaculos.md)** |
| El código | [`src/`](src), [`sql/`](sql) y [`tests/`](tests) |

## En 30 segundos

- **El problema:** antes de cada game, los dos equipos se turnan para prohibir (*ban*) y elegir
  (*pick*) campeones. Son 20 turnos, con más de 100 opciones en cada uno.
- **Los datos:** 6.209 games profesionales desde 2024, con 124.180 picks y bans, descargados
  de la API de GRID.
- **El resultado:** en partidos que no usó para entrenar, el campeón elegido está entre las
  5 primeras opciones del modelo el **60 %** de las veces en picks y el **62 %** en bans. Con
  la regla simple de proponer los más elegidos, 27 % y 42 %.

**Qué hay detrás:** cliente GraphQL con límite de pedidos y descarga que se puede retomar,
controles de calidad de los datos, validación temporal (entrenar con el pasado, medir en el
futuro), chequeos de que no se use información del futuro y una página web para probarlo.

## Resultados

Un acierto **top-5** significa que el campeón real estaba entre las 5 primeras opciones.
Medido en 776 games desde agosto de 2026, posteriores a todo el entrenamiento:

| | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| Picks, baseline | 6,4 % | 17,8 % | 26,9 % |
| **Picks, modelo** | **24,5 %** | **45,3 %** | **58,1 %** |
| Bans, baseline | 14,9 % | 31,0 % | 41,6 % |
| **Bans, modelo** | **23,7 %** | **48,1 %** | **61,4 %** |

- **Baseline:** los campeones más elegidos en los últimos 200 games (100 para bans)
  que sigan disponibles.
- **Modelo:** gradient boosting que puntúa a cada campeón disponible según el meta
  reciente, los hábitos de los equipos y lo ya elegido en el draft y en la serie.
- **Variante con jugadores** (`src/jugadores.py`): suma qué campeones usa cada titular.
  El top-5 sube a 60,1 % en picks y 62,0 % en bans; el top-1 casi no cambia. Es la que
  usa la página.
- **Validación temporal:** la configuración se eligió con junio y julio de 2026. El test se
  usó tres veces: para este modelo, para confirmar la variante con jugadores y para
  comprobar los porcentajes.

![Modelo contra baseline](graficos/5_modelo_contra_baseline.png)

## Qué muestra la página

La página corre en la computadora, no está publicada en internet. Así se ve:

**Predecir un draft.** Las 5 opciones más probables, con el motivo de cada una.

![Predictor con un draft de Bilibili Gaming contra T1 en el turno 20](graficos/pagina.png)

*Es un ejemplo de uso, no una prueba de acierto: el historial del modelo ya incluye ese game.*

**Estudiar a un equipo.** Qué le banean, qué juega cada titular y qué duplas repite.

![Fichas de Gen.G y T1](graficos/equipos.png)

<details>
<summary><b>Todo lo que hace, en detalle</b></summary>

- **Chance de cada campeón.** Los porcentajes se comprobaron con `src/calibrar.py`: cuando el
  modelo le dio a un pick entre 20 y 30 %, salió el 23 % de las veces; en bans, el 24 %.
- **Por qué lo propone.** Frases como "combina con Xayah: juntos en 125 games". `src/explicar.py`
  mide con valores de Shapley qué datos empujan a cada campeón. 649 frases con números
  coinciden con los datos crudos.
- **Posición de cada pick.** GRID no la informa, así que se deduce. Desde agosto de 2026, el 98 %
  de los campeones quedó en su lugar.
- **Plan del draft.** Duplas frecuentes, qué línea se aseguró primero y estilo de los campeones
  (`src/plan.py`). Es una descripción: no usa el modelo.
- **Chance de ganar de cada equipo.** Sale de `src/ganador.py`, con la fuerza de los equipos (Elo),
  la experiencia de los titulares y la serie. Acierta el 61 % de los games. No cambia con el
  draft; el porqué está en [Obstáculos y aprendizajes](docs/obstaculos.md).
- **Partidos jugados, turno por turno.** Los 776 games desde agosto de 2026: qué esperaba el modelo
  en cada turno, qué salió y qué fue lo más inesperado. El modelo se entrenó con partidos
  anteriores y en cada game usa solo lo que se sabía ese día (`src/repeticion.py`).
- **Ficha de cada equipo** (pestaña "Equipos y ligas"). Bans de respeto, jugadores, duplas y qué posición elige primero,
  comparado con su liga. Son consultas SQL (`sql/`) sobre los partidos del año, sin el modelo.
  Los bans que llamaban la atención en la primera mitad de 2026 siguieron pasando 1,7 veces
  más de lo esperable en la segunda.
- **Equipos ordenados por fuerza.** Las ligas van según sus cruces internacionales del último
  año, teniendo en cuenta contra quién jugó cada una (Bradley-Terry); los equipos, por Elo.
- **LCK, LPL y LEC frente a frente.** En 2026 la LPL eligió antes el top (en el 50 % de los drafts
  estaba entre los 3 primeros picks; LCK 43 %, LEC 39 %) y la LEC fue la liga más variada. Las
  diferencias de campeones son más bien modas: de una mitad del año a la otra bajan de 20
  puntos a 4 (`src/ligas.py`).
- **El año en números** (pestaña "El año", `src/anio.py`). *Flex picks*, los campeones más raros y los "de
  autor", que juega casi una sola persona.
- **Qué cambió con *fearless*.** En series de LCK y LEC con tres games, cada 15 games aparecen 73
  campeones distintos en el tercero y 59 en el primero. En 2024, sin esa regla, eran 60 y 59.
- **Lado azul o abrir el draft.** Hasta 2025 iban siempre juntos; en 2026 se pueden separar. El azul ganó
  el 55,7 %, 2,3 puntos más de lo esperable por el nivel de los equipos (rango de 0,4 a 4,2). Abrir el
  draft no mostró ventaja: 0,2 puntos, de -1,7 a 2,2.
- **Cuando Riot toca a un campeón.** Si lo mejora, su presencia sube 2,5 puntos más que la de campeones
  igual de usados (rango de 0,9 a 4,1); si lo empeora, baja 3,3 (de 1,0 a 5,6). Son promedios chicos: solo
  el 12 % de los mejorados sube más de 10 puntos.
- **Cambios de cada parche.** Se leen de las notas oficiales de Riot (`src/parches.py`) y se
  muestran como contexto: el modelo no los usa.
- **Modo teclado.** Para seguir un partido en vivo sin el mouse: `1` a `5` elige de la lista,
  escribir un nombre (o un apodo, como `mf` o `j4`) y `Enter` lo carga, y `Ctrl + Z` deshace.
- **El draft no se pierde.** Queda guardado en el navegador y vuelve al recargar la página.
- **Acierto en vivo.** Cuenta cuántas veces acierta mientras se carga un draft. Con partidos que
  el modelo ya conoce, sale más alto que el real.

</details>

## Stack

Python, SQL (DuckDB), requests, pandas, numpy, scikit-learn, matplotlib, seaborn y pytest.

## Cómo correrlo (Windows)

Hace falta una key propia de GRID y descargar los datos: no se publican acá.

<details>
<summary><b>Instalación, comandos y tests</b></summary>

### Instalar y armar los datos

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copiar `.env.example` como `.env`, completar la key propia de GRID y después:

```powershell
.venv\Scripts\python.exe src\explorar_schema.py
.venv\Scripts\python.exe src\probar_draft.py
.venv\Scripts\python.exe src\catalogo.py
.venv\Scripts\python.exe src\descargar.py
.venv\Scripts\python.exe src\tabla.py
.venv\Scripts\python.exe src\baseline.py
.venv\Scripts\python.exe src\modelo.py validar
.venv\Scripts\python.exe src\modelo.py test
.venv\Scripts\python.exe src\jugadores.py tabla
.venv\Scripts\python.exe src\jugadores.py test
.venv\Scripts\python.exe src\calibrar.py validar
.venv\Scripts\python.exe src\calibrar.py test
.venv\Scripts\python.exe src\ganador.py validar
.venv\Scripts\python.exe src\ganador.py test
.venv\Scripts\python.exe src\plan.py
.venv\Scripts\python.exe src\fichas.py tabla
.venv\Scripts\python.exe src\fichas.py comprobar
.venv\Scripts\python.exe src\ligas.py tabla
.venv\Scripts\python.exe src\anio.py
.venv\Scripts\python.exe src\repeticion.py tabla
.venv\Scripts\python.exe src\repeticion.py fallas
.venv\Scripts\python.exe src\ligas.py comprobar
.venv\Scripts\python.exe src\parches.py tabla
.venv\Scripts\python.exe src\parches.py validar
.venv\Scripts\python.exe src\parches.py temporada
.venv\Scripts\python.exe src\graficos.py
.venv\Scripts\python.exe src\ejemplo.py 3012978 1
```

### Probarlo con un draft

Requiere haber corrido los pasos anteriores.

```powershell
.venv\Scripts\python.exe src\servidor.py
```

Cuando diga "Listo", abrir http://localhost:8765. Funciona solo en la computadora donde se corre.
Los retratos se cargan del sitio de imágenes de Riot: sin internet, se ven las iniciales.

### Abrir el notebook

En GitHub se lee sin instalar nada. Para correrlo hacen falta los datos y los modelos:

```powershell
.venv\Scripts\python.exe -m pip install jupyterlab==4.7.0
.venv\Scripts\python.exe -m jupyter lab notebooks\recorrido.ipynb
```

### Tests

```powershell
.venv\Scripts\python.exe -m pytest tests
```

Tardan segundos y usan drafts inventados: no hace falta la key ni descargar nada. Comprueban,
entre otras cosas, que el modelo no mire partidos ni turnos futuros, que no proponga campeones
ya usados, que los drafts mal registrados queden afuera y que la página rechace drafts imposibles.
GitHub los corre solo en cada subida.

</details>

## Estructura

- `src/`: código (cliente de la API, exploración, parseo y modelos)
- `sql/`: consultas de las fichas, de la comparación de ligas y del resumen del año
- `data/raw/`: respuestas crudas de la API
- `data/processed/`: tablas listas para analizar
- `graficos/`: gráficos generados, capturas y GIF de la página
- `tests/`: tests automáticos
- `notebooks/`: recorrido por el proyecto, paso a paso
- `docs/`: ficha del modelo, próxima versión, obstáculos y aprendizajes

## Uso de los datos

**Official Riot Esports Data powered by GRID**

lol-draft-analytics and any product on it are not endorsed or sponsored by Riot Games or GRID.

lol-draft-analytics was created under Riot Games' "Legal Jibber Jabber" policy using assets owned
by Riot Games. Riot Games does not endorse or sponsor this project.

Proyecto personal y académico, **estrictamente no comercial**, y **sin ninguna relación con
apuestas**. Los datos descargados y los modelos entrenados no se publican en este repositorio.
Las imágenes de campeones son de Riot Games (Data Dragon).

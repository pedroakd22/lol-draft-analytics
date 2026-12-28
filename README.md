# lol-draft-analytics

**¿Se puede anticipar qué campeón va a elegir un equipo profesional de League of Legends?**
Este proyecto predice el próximo pick o ban de un draft, con datos oficiales de GRID
(Riot Open Access) y un modelo de machine learning en Python.

![Página del predictor con un draft de T1 contra Bilibili Gaming en el turno 20](graficos/pagina.png)

*La página local con un draft de Worlds 2026. Es un ejemplo de uso, no una prueba de acierto:
el historial del modelo ya incluye ese game.*

## En 30 segundos

- **El problema:** antes de cada game, los dos equipos se turnan para prohibir (*ban*) y elegir
  (*pick*) campeones. Son 20 turnos, con más de 100 opciones en cada uno.
- **Los datos:** 6.209 games profesionales desde 2024, con 124.180 picks y bans, descargados
  de la API de GRID.
- **El resultado:** en partidos que no usó para entrenar, el campeón elegido está entre las
  5 primeras opciones del modelo el **60 %** de las veces en picks y el **62 %** en bans. Con
  la regla simple de proponer los más elegidos, 27 % y 42 %.
- **El hallazgo:** el draft dice muy poco sobre quién gana. Sumarlo a la fuerza de los equipos
  no mejoró la predicción de forma medible.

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
- **Validación temporal:** la configuración se eligió con junio y julio de 2026. El test se
  usó tres veces: para este modelo, para confirmar la variante con jugadores y para
  comprobar los porcentajes.
- **Variante con jugadores** (`src/jugadores.py`): suma qué campeones usa cada titular.
  El top-5 sube a 60,1 % en picks y 62,0 % en bans; el top-1 casi no cambia. Es la que
  usa la página.

![Modelo contra baseline](graficos/5_modelo_contra_baseline.png)

## ¿Se cumplen los porcentajes?

La página muestra la chance de cada campeón en el turno. Para saber si es confiable,
`src/calibrar.py` junta todas las veces que el modelo dio una chance parecida y mira en
cuántas el campeón salió de verdad. En los mismos 776 games:

| Chance que dio el modelo | Picks: dijo / pasó | Bans: dijo / pasó |
|---|---|---|
| 5 a 10 % | 7,1 % / 6,9 % | 7,1 % / 6,8 % |
| 10 a 20 % | 13,7 % / 12,9 % | 13,8 % / 12,9 % |
| 20 a 30 % | 23,8 % / 23,2 % | 24,0 % / 24,0 % |
| 30 a 50 % | 37,3 % / 40,2 % | 37,0 % / 36,8 % |
| Más de 50 % | 62,8 % / **81,6 %** | 59,3 % / 58,4 % |

- **Cómo se calculan:** los puntajes del modelo se reparten para que cada turno sume 100 %.
  Se probó un ajuste extra con junio y julio y casi no mejoraba, así que no se usa.
- **Dónde falla:** cuando está muy seguro de un pick se queda corto. Son pocos casos (402).

## ¿Por qué propone a cada campeón?

Debajo de cada campeón, la página cuenta qué lo favorece: "combina con Xayah: juntos en 125
games", "Peyz lo jugó 19 veces en 2026".

- **Cómo se elige la razón:** `src/explicar.py` mide con valores de Shapley cuánto empuja
  cada grupo de datos (meta, momento del draft, equipo, rival, compañeros, enfrentamientos,
  serie y jugadores), comparado con los 20 candidatos más fuertes del turno.
- **Cuándo se muestra:** solo si empuja a favor y el hecho se ve en los partidos. Si no, se
  pasa a la siguiente o no se muestra ninguna.
- **Qué se comprobó:** 649 frases con números coinciden con los datos crudos. En 240 turnos,
  neutralizar el dato principal le baja 11,8 puntos a la chance del primer campeón; hacerlo
  con uno que no se cita, 0,4.
- **Límite:** explica qué mira el modelo, no qué piensa el equipo. Que dos cosas coincidan
  seguido no significa que una cause la otra.

## ¿A qué apunta cada draft?

Debajo de los picks, la página describe el draft de cada equipo. Esto no usa el modelo: lo
calcula `src/plan.py` contando partidos de 2026.

- **Dupla:** campeones que salen juntos mucho más de lo esperable, como Yunara y Lulu
  (303 games juntos).
- **Prioridad:** si el equipo aseguró la botlane en sus 3 primeros picks (42 % de los
  drafts) o la dejó para el final (23 %). GRID no informa la posición de cada jugador, así
  que se deduce: cada equipo tiene una persona por puesto, y cada una repite el suyo. En 1.552
  drafts de equipo desde agosto de 2026, el 98 % de los campeones quedó en su posición.
- **Estilo:** campeones para pelear juntos, proteger al tirador, atrapar, desgastar o dividir
  el mapa. Es una clasificación hecha a mano.
- **Qué se comprobó:** las cuentas de 266 duplas coinciden con los datos crudos. El estilo,
  en cambio, **no mostró un patrón**: salvo desgaste (2,8 % contra 2,2 %), ninguno aparece más
  que en drafts mezclados al azar. Describe a los campeones, no prueba un plan.

## ¿Ayudan las notas de parche?

No de forma medible. `src/parches.py` lee las notas oficiales de Riot desde 2024 (72 parches) y
deduce de los números si cada campeón mejoró o empeoró. Con eso se entrenó una variante del
modelo que además sabe qué cambios todavía no se reflejan en los partidos:

| Top-5 | Sin parches | Con parches | Cambio, rango 95 % |
|---|---|---|---|
| Picks, junio y julio de 2026 | 57,1 % | 57,5 % | -0,4 a 1,1 puntos |
| Bans, junio y julio de 2026 | 61,3 % | 60,9 % | -1,2 a 0,5 puntos |
| Picks, inicio de temporada 2026 | 59,6 % | 59,5 % | -0,6 a 0,4 puntos |
| Bans, inicio de temporada 2026 | 59,9 % | 60,2 % | -0,3 a 0,8 puntos |

- **Qué se hizo:** el modelo quedó igual. La página muestra los cambios como contexto y avisa
  cuando todavía no hay partidos de un parche.
- **Qué se comprobó:** en 527 casos donde el resumen de Riot es claro, la lectura automática
  coincide en el 91 %. En 4 casos salió al revés y los demás quedaron como "ajuste".
- **Límite:** no incluye objetos, runas ni correcciones entre parches.

## ¿El draft predice quién gana?

Muy poco. `src/ganador.py` compara capas de información, con el draft ya terminado, en
774 games desde agosto de 2026:

| Qué mira el modelo | Acierto | Log loss (menos es mejor) |
|---|---|---|
| Solo el lado (siempre azul) | 58,7 % | 0,685 |
| Solo los campeones | 58,1 % | 0,681 |
| Campeones y quién los juega | 58,4 % | 0,667 |
| **Fuerza de los equipos** | **60,9 %** | **0,643** |
| Equipos + campeones | 61,0 % | 0,643 |
| Todo junto | 60,5 % | 0,644 |

- **Los equipos aportan información:** su mejora en log loss se distingue del azar. La del
  acierto no alcanza a distinguirse.
- **Sumar el draft a los equipos no mejora nada medible.** No prueba que el draft no
  importe: dice que, con estos datos y este método, su efecto no se ve.
- **Fuerza de los equipos:** Elo, experiencia de los jugadores y marcador de la serie.
- **Configuración:** se eligió con junio y julio de 2026, y el test de este modelo se
  corrió una sola vez.

La página muestra la chance de ganar de cada equipo con la versión "fuerza de los equipos".
Por eso no se mueve al cargar el draft: cambia con los equipos, los titulares y la serie. En el
test, cuando le dio al favorito entre 60 y 70 %, ganó el 66 % de las veces; entre 70 y 80 %, el
71 %; y con más de 80 %, el 88 % (solo 42 games). Por debajo del 60 % ganó el 51 %: es casi una
moneda al aire. La fuerza es del equipo y no de cada jugador, así que tarda en reflejar un cambio
de plantel.

## Uso de los datos

Proyecto personal y académico, **estrictamente no comercial**, y **sin ninguna
relación con apuestas**. Los datos descargados y los modelos entrenados
no se publican en este repositorio. Proyecto independiente, sin afiliación con Riot Games
ni con GRID, ni respaldo de ninguno de los dos. Las imágenes de campeones son de Riot Games
(Data Dragon).

## Stack

Python, requests, pandas, numpy, scikit-learn, matplotlib y seaborn.

## Cómo correrlo (Windows)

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
.venv\Scripts\python.exe src\parches.py tabla
.venv\Scripts\python.exe src\parches.py validar
.venv\Scripts\python.exe src\parches.py temporada
.venv\Scripts\python.exe src\graficos.py
.venv\Scripts\python.exe src\ejemplo.py 3012978 1
```

## Probarlo con un draft

Requiere haber corrido los pasos anteriores.

```powershell
.venv\Scripts\python.exe src\servidor.py
```

Cuando diga "Listo", abrir http://localhost:8765. La página muestra el top-5 en cada
turno con sus porcentajes y razones, describe el plan de cada draft, da la chance de ganar de cada equipo, recuerda los campeones
usados en la serie y permite cambiar los titulares. Ordena los picks por posición y, a medida
que se carga el draft, cuenta el acierto del modelo. Con partidos que el modelo ya conoce, ese
acierto sale más alto que el real. Funciona solo en la computadora donde se corre.
Los retratos se cargan del sitio de imágenes de Riot: sin internet, se ven las iniciales.

## Estructura

- `src/`: código (cliente de la API, exploración, parseo y modelos)
- `data/raw/`: respuestas crudas de la API
- `data/processed/`: tablas listas para analizar
- `graficos/`: gráficos generados y captura de la página

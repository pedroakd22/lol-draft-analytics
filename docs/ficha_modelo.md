# Ficha del modelo

Qué hace el modelo de la página, con qué datos y dónde falla. El resumen del proyecto está en el
[README](../README.md) y las pruebas que no funcionaron, en [Obstáculos](obstaculos.md).

*Official Riot Esports Data powered by GRID. lol-draft-analytics and any product on it are not
endorsed or sponsored by Riot Games or GRID.*

## En pocas palabras

- **Qué hace:** en cada turno de un draft profesional, ordena los campeones disponibles según la
  chance de que sean el próximo pick o ban.
- **Qué no hace:** no dice qué campeón *conviene* elegir ni quién va a ganar. Imita lo que los
  equipos suelen hacer.
- **Qué tan bien:** el campeón real está entre sus 5 primeras opciones el 60 % de las veces en
  picks y el 62 % en bans.
- **Cuándo desconfiar:** con campeones poco usados, en el primero de dos picks seguidos y cuando su
  favorito tiene menos de 20 %.

## Para qué sirve y para qué no

| Sirve para | No sirve para |
|---|---|
| Seguir un draft y ver qué se esperaba | Decidir qué conviene elegir |
| Encontrar elecciones poco habituales | Apostar: el proyecto no tiene ninguna relación con apuestas |
| Aprender cómo se arma y se prueba un modelo | Partidas comunes: solo vio partidos profesionales |

## Cómo funciona

- **Tipo:** dos modelos de *gradient boosting* de scikit-learn, uno para picks y otro para bans. Cada
  uno suma 300 árboles de decisión chicos, y cada árbol corrige un poco a los anteriores.
- **Qué mira:** 33 datos por campeón. Por ejemplo, cuánto se usa en ese momento, los hábitos de los
  dos equipos, si combina con lo ya elegido, qué pasó antes en la serie y cuánto lo usa cada titular.
- **Qué supone:** que los 5 titulares de cada equipo se conocen antes del draft.
- **Qué devuelve:** una chance para cada campeón disponible. En cada turno suman 100 %.

## Con qué datos

| | |
|---|---|
| Fuente | API de GRID (Riot Open Access) |
| Total | 6.209 games profesionales, del 13/01/2024 al 14/11/2026 |
| Ligas | LCK, LPL, LEC, LCS, LTA, CBLOL y LCP, más Worlds, MSI y First Stand |
| Entrenamiento | 5.131 games, de marzo de 2024 a julio de 2026 |
| Prueba | 776 games, desde agosto de 2026 |

- Enero y febrero de 2024 no se usan como ejemplos: solo sirven para tener historial.
- **La prueba siempre es posterior al entrenamiento**, y en cada partido el modelo usa solo lo de los
  días anteriores. Si no, sería como tomarle un examen que ya vio.
- Quedaron afuera 93 games con el draft mal registrado.

## Dónde falla

Todos los números son *top-5* (el campeón real estaba entre las 5 primeras opciones) en los 776
games de prueba. Se miraron para describir el modelo, no para ajustarlo.

### Con lo poco habitual

| Veces que se eligió en los 30 días anteriores | Top-5 | Picks |
|---|---|---|
| 50 o más | 76 % | 3.474 |
| 20 a 49 | 53 % | 2.428 |
| 5 a 19 | 44 % | 1.530 |
| **0 a 4** | **16 %** | 328 |

También le cuesta cuando un jugador usa un campeón por primera vez en los datos: 31 %, contra 63 %
cuando ya lo había jugado. Es esperable, porque aprende del pasado. **Por eso, que algo le resulte
raro no quiere decir que sea malo.**

### Con dos picks seguidos

Cuando un equipo elige dos campeones seguidos, acierta el primero el 49 % de las veces y el segundo
el 70 %. El orden entre los dos suele dar lo mismo para el equipo, y el modelo no lo puede saber:
el 70 % de las veces, *alguno* de los dos estaba en su lista del primer turno. Parte de esa
diferencia es porque ahí tiene dos oportunidades de acertar.

### Cuando duda, y avisa

| Chance que le da a su favorito | Top-5 en picks | Top-5 en bans |
|---|---|---|
| Hasta 20 % | 50 % | 52 % |
| 20 a 30 % | 62 % | 64 % |
| 30 a 50 % | 76 % | 76 % |
| Más de 50 % | 90 % | 88 % |

Es una buena señal: cuando está más seguro, acierta más.

### Otros casos

- **Al final de una serie larga.** En picks baja de 61 % en el primer game a 53 % en el cuarto y 50 % en
  el quinto. Una explicación posible es que, con *fearless*, los más usados ya no están disponibles. Del quinto hay
  solo 21 games: es una pista, no una conclusión.
- **Al empezar la temporada.** En una simulación de enero de 2026, la primera semana bajó a 52 % en
  picks y 55 % en bans.
- **Con campeones nuevos.** Si un campeón nunca apareció en los datos, no lo puede proponer.
- **En un solo draft puede dar muy distinto.** El promedio es 12 de 20 turnos, pero entre los 776 hay
  drafts con 6 y otros con 19.

**Donde casi no cambia es entre ligas:** en picks va de 56 % (LCP) a 61 % (LCK), y en bans, de
60 % (Worlds) a 64 % (LCK).

## Lo que falta o no se sabe

- **No conoce los motivos.** No sabe qué entrenó cada equipo, qué estrategia preparó ni si hay un
  jugador lesionado.
- **No lee las notas de parche.** Se probó y no mejoró. Tarda unos días de partidos en notar un cambio.
- **La prueba se usó más de una vez.** Fueron tres veces, así que el resultado podría ser un poco
  optimista. Lo confirmaría una temporada nueva.
- **Envejece.** El juego cambia todo el tiempo: sin partidos nuevos, es esperable que acierte cada vez menos.

## Cómo repetir estos números

```powershell
.venv\Scripts\python.exe src\jugadores.py test
.venv\Scripts\python.exe src\repeticion.py tabla
.venv\Scripts\python.exe src\repeticion.py fallas
```

Proyecto personal y académico, estrictamente no comercial. Los datos y los modelos entrenados no se
publican en el repositorio.

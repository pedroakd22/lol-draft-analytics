# Obstáculos y aprendizajes

Lo que no funcionó, los límites y los problemas del camino. El resumen del proyecto está en el
[README](../README.md).

*Official Riot Esports Data powered by GRID. lol-draft-analytics and any product on it are not
endorsed or sponsored by Riot Games or GRID.*

## Pruebas que no mejoraron el modelo

### El draft casi no dice quién gana

`src/ganador.py` compara capas de información, con el draft ya terminado, en 774 games desde
agosto de 2026:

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
- **Configuración:** se eligió con junio y julio de 2026, y el test de este modelo se
  corrió una sola vez.

Por eso la página usa la versión "fuerza de los equipos" y la chance no se mueve al cargar el
draft. En el test, así le fue al favorito:

| Chance que le dio | Ganó | Games |
|---|---|---|
| 50 a 60 % | 51 % | 369 |
| 60 a 70 % | 66 % | 241 |
| 70 a 80 % | 71 % | 122 |
| Más de 80 % | 88 % | 42 |

Por debajo del 60 % es casi una moneda al aire. Además, la fuerza es del equipo y no de cada
jugador, así que tarda en reflejar un cambio de plantel.

### Las notas de parche no ayudan a predecir

`src/parches.py` lee las notas oficiales de Riot desde 2024 (72 parches) y deduce de los números
si cada campeón mejoró o empeoró. Con eso se entrenó una variante del modelo que además sabe qué
cambios todavía no se reflejan en los partidos:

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

### El estilo de los drafts no mostró un patrón

Los campeones se clasificaron a mano según para qué sirven: pelear juntos, proteger al tirador,
atrapar, desgastar o dividir el mapa. Salvo desgaste (2,8 % contra 2,2 %), ningún estilo aparece
más que en drafts mezclados al azar. La página lo muestra como descripción de los campeones, no
como prueba de un plan.

### Ajustar los porcentajes casi no cambiaba nada

Los puntajes del modelo se reparten para que cada turno sume 100 %. Se probó un ajuste extra con
junio y julio y casi no mejoraba, así que no se usa. Esto es lo que dijo el modelo y lo que pasó
en los 776 games de prueba:

| Chance que dio el modelo | Picks: dijo / pasó | Bans: dijo / pasó |
|---|---|---|
| 5 a 10 % | 7,1 % / 6,9 % | 7,1 % / 6,8 % |
| 10 a 20 % | 13,7 % / 12,9 % | 13,8 % / 12,9 % |
| 20 a 30 % | 23,8 % / 23,2 % | 24,0 % / 24,0 % |
| 30 a 50 % | 37,3 % / 40,2 % | 37,0 % / 36,8 % |
| Más de 50 % | 62,8 % / **81,6 %** | 59,3 % / 58,4 % |

Cuando está muy seguro de un pick se queda corto. Son pocos casos (402).

## Problemas con los datos

- **Drafts mal registrados.** 93 games no pasaron los controles (turnos desordenados, picks que
  no coinciden con los campeones jugados) y quedaron afuera, con el motivo anotado.
- **La posición de cada jugador no está.** Se deduce: cada equipo tiene una persona por puesto, y
  cada una repite el suyo. En 1.552 drafts de equipo desde agosto de 2026, el 98 % de los
  campeones quedó en su posición.
- **Los parches tienen dos numeraciones.** Riot los llama por el año (26.4) y GRID con la
  numeración vieja (16.4). Hubo que unirlas.
- **La hora de la computadora cambiaba las cuentas:** al agrupar por mes en SQL, los partidos del
  día 1 caían en el mes anterior, porque la base usaba la hora de Argentina. Lo mostró un recuento
  hecho aparte con pandas. Ahora se fija la hora UTC y hay un test que lo cuida.
- **La página a veces se congelaba al recargar.** Atendía de a un pedido, y los navegadores suelen abrir una
  conexión de más sin usarla: todo quedaba esperando a esa. Se veía cada tanto y parecía casualidad. Se
  confirmó abriendo una conexión muda a propósito. Ahora atiende varias a la vez y hay un test que lo cuida.
- **El lado azul parecía dar más ventaja de la que da.** En 2026 ganó el 55,7 %, pero ahí también jugaron
  equipos algo mejores. Descontando el nivel, quedan 2,3 puntos.

## Límites

- **Arranque de temporada.** En una simulación de enero de 2026, el top-5 de la primera semana
  bajó a 52 % en picks y 55 % en bans. En las semanas 3 y 4 ya estaba en 63 % y 62 %.
- **Campeones sin partidos.** Si un campeón nunca aparece en los datos, el modelo no lo puede
  proponer y la página no lo ofrece.
- **Las razones explican al modelo, no al equipo.** Que dos cosas coincidan seguido no significa
  que una cause la otra. Como control, en 240 turnos, neutralizar el dato que se cita le baja 11,8
  puntos a la chance del primer campeón; hacerlo con uno que no se cita, 0,4.

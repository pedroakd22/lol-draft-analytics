-- Campeones "de autor": un solo jugador hizo buena parte de los games del año con ese campeón.
WITH por_jugador AS (
    SELECT campeon, jugador_id, any_value(jugador) AS jugador,
           count(*) AS games, count(*) FILTER (WHERE gano) AS ganados
    FROM picks
    GROUP BY campeon, jugador_id
)
SELECT *, sum(games) OVER (PARTITION BY campeon)::INT AS total
FROM por_jugador
QUALIFY games >= 5 AND games >= 0.3 * total
ORDER BY games / total DESC, games DESC, campeon;

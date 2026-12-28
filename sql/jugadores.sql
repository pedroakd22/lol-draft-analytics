-- Los 3 campeones más usados por cada jugador.
-- Se numeran con row_number y QUALIFY se queda con los primeros.
WITH por_campeon AS (
    SELECT
        equipo_id, jugador_id, jugador, puesto, campeon,
        count(*) AS games,
        count(*) FILTER (WHERE gano) AS ganados
    FROM picks
    GROUP BY ALL
)
SELECT
    *,
    sum(games) OVER (PARTITION BY equipo_id, jugador_id) AS total
FROM por_campeon
QUALIFY row_number() OVER (
    PARTITION BY equipo_id, jugador_id ORDER BY games DESC, ganados DESC, campeon) <= 3
ORDER BY equipo_id, jugador_id, games DESC, ganados DESC, campeon;

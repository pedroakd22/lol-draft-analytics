-- Flex picks: campeones que se juegan de verdad en más de una posición.
-- La posición es la habitual de cada jugador, que se deduce (GRID no la informa).
WITH por_puesto AS (
    SELECT campeon, puesto, count(*) AS games, count(*) FILTER (WHERE gano) AS ganados
    FROM picks
    GROUP BY campeon, puesto
),
-- Equipos que lo usaron ellos mismos en dos posiciones: son los que pueden esconderla
por_equipo AS (
    SELECT campeon, count(*) FILTER (WHERE n >= 2) AS equipos
    FROM (SELECT campeon, equipo_id, count(DISTINCT puesto) AS n FROM picks GROUP BY ALL)
    GROUP BY campeon
)
SELECT
    p.campeon, p.puesto, p.games, p.ganados, e.equipos,
    sum(p.games) OVER (PARTITION BY p.campeon)::INT AS total
FROM por_puesto AS p
JOIN por_equipo AS e USING (campeon)
-- El segundo puesto tiene que ser una costumbre, no una rareza
QUALIFY nth_value(p.games, 2) OVER (
    PARTITION BY p.campeon ORDER BY p.games DESC, p.puesto
    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) >= greatest(10, 0.2 * total)
ORDER BY p.campeon, p.games DESC, p.puesto;

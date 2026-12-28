-- Las parejas de campeones que más repite cada equipo.
-- La tabla se une consigo misma: a.campeon < b.campeon evita contar cada par dos veces.
SELECT
    a.equipo_id, a.campeon AS uno, b.campeon AS otro,
    count(*) AS games,
    count(*) FILTER (WHERE a.gano) AS ganados
FROM picks AS a
JOIN picks AS b USING (game_id, equipo_id)
WHERE a.campeon < b.campeon
GROUP BY a.equipo_id, a.campeon, b.campeon
HAVING count(*) >= 4
QUALIFY row_number() OVER (PARTITION BY a.equipo_id ORDER BY games DESC, ganados DESC, uno, otro) <= 5
ORDER BY a.equipo_id, games DESC, ganados DESC;

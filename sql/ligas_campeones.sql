-- Presencia de cada campeón en LCK, LPL y LEC: en qué parte de los games en que estaba
-- disponible lo eligieron o lo banearon.
-- `esperado` es la presencia que tendría si la liga jugara como las otras dos en el mismo mes.
WITH games AS (
    SELECT DISTINCT game_id, liga, mes, bloqueados
    FROM drafts
    WHERE liga IN ('LCK', 'LPL', 'LEC')
),
por_mes AS (
    SELECT
        g.liga, g.mes, c.campeon,
        count(*) AS posibles,
        count(t.campeon) AS presente,
        count(*) FILTER (WHERE t.tipo = 'pick') AS picks
    FROM games AS g
    CROSS JOIN (SELECT DISTINCT campeon FROM turnos) AS c
    LEFT JOIN turnos AS t ON t.game_id = g.game_id AND t.campeon = c.campeon
    WHERE NOT list_contains(g.bloqueados, c.campeon)
    GROUP BY g.liga, g.mes, c.campeon
),
con_otras AS (
    SELECT
        *,
        sum(presente) OVER w - presente AS presente_otras,
        sum(posibles) OVER w - posibles AS posibles_otras
    FROM por_mes
    WINDOW w AS (PARTITION BY mes, campeon)
)
SELECT
    liga, campeon,
    sum(posibles)::INT AS posibles,
    sum(presente)::INT AS presente,
    sum(picks)::INT AS picks,
    sum(posibles * presente_otras / posibles_otras) AS esperado,
    -- En cuántos meses se pudo comparar, y en cuántos apareció más que en las otras dos
    count(*) FILTER (WHERE posibles >= 20 AND posibles_otras >= 20) AS meses,
    count(*) FILTER (WHERE posibles >= 20 AND posibles_otras >= 20
                     AND presente / posibles > presente_otras / posibles_otras) AS meses_mas
FROM con_otras
WHERE posibles_otras > 0
GROUP BY liga, campeon;

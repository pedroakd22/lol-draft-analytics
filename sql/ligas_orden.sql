-- En qué parte de sus games cada equipo de LCK, LPL y LEC cubrió cada posición en sus
-- 3 primeros picks. Un renglón por equipo: así un equipo con muchos games no pesa de más.
WITH totales AS (
    SELECT liga, equipo_id, count(*) AS games
    FROM drafts
    WHERE liga IN ('LCK', 'LPL', 'LEC')
    GROUP BY liga, equipo_id
)
SELECT
    t.liga, t.equipo_id, u.puesto,
    count(DISTINCT p.game_id) / any_value(t.games) AS parte
FROM totales AS t
CROSS JOIN (SELECT DISTINCT puesto FROM puestos) AS u
JOIN drafts AS d ON d.liga = t.liga AND d.equipo_id = t.equipo_id
LEFT JOIN picks AS p
    ON p.game_id = d.game_id AND p.equipo_id = d.equipo_id
    AND p.puesto = u.puesto AND p.orden <= 3
GROUP BY t.liga, t.equipo_id, u.puesto;

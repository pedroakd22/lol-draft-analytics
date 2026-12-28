-- En qué parte de sus drafts cada equipo cubrió cada posición en sus 3 primeros picks,
-- y cuánto lo hace el promedio de su liga.
WITH primeros AS (
    SELECT p.equipo_id, d.liga, p.puesto, count(DISTINCT p.game_id) AS veces
    FROM picks AS p
    JOIN drafts AS d USING (game_id, equipo_id)
    WHERE p.orden <= 3
    GROUP BY ALL
),
totales AS (
    SELECT equipo_id, liga, count(*) AS games
    FROM drafts
    GROUP BY ALL
),
-- Todas las combinaciones, para que un cero cuente como cero y no desaparezca
grilla AS (
    SELECT t.equipo_id, t.liga, t.games, u.puesto, coalesce(p.veces, 0) AS veces
    FROM totales AS t
    CROSS JOIN (SELECT DISTINCT puesto FROM puestos) AS u
    LEFT JOIN primeros AS p USING (equipo_id, liga, puesto)
),
por_liga AS (
    SELECT liga, puesto, sum(veces) / sum(games) AS parte
    FROM grilla
    GROUP BY ALL
)
SELECT
    g.equipo_id, g.puesto,
    sum(g.veces) / sum(g.games) AS parte,
    sum(l.parte * g.games) / sum(g.games) AS parte_liga   -- pesada por dónde jugó
FROM grilla AS g
JOIN por_liga AS l USING (liga, puesto)
GROUP BY ALL;

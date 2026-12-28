-- Bans fuera de lo común, en las dos direcciones:
--   recibido: lo que los rivales le sacan a este equipo ("bans de respeto")
--   hecho:    lo que este equipo le saca a los demás
--
-- Un campeón puede estar baneado seguido solo porque está fuerte. Por eso se compara con lo
-- esperable: cuánto lo banean en los drafts de los demás, en la misma liga y el mismo mes.
WITH bans AS (
    SELECT game_id, 'hecho' AS sentido, equipo_id, campeon FROM turnos WHERE tipo = 'ban'
    UNION ALL
    SELECT game_id, 'recibido', rival_id, campeon FROM turnos WHERE tipo = 'ban'
),
-- Un renglón por equipo, liga, mes y campeón: en cuántos drafts se podía banear y en cuántos pasó.
-- No cuenta si ya se había jugado en la serie, ni si lo baneó el otro lado.
casos AS (
    SELECT
        s.sentido, d.equipo_id, d.liga, d.mes, c.campeon,
        count(*) AS posibles,
        count(b.campeon) AS veces
    FROM drafts AS d
    CROSS JOIN (SELECT DISTINCT campeon FROM bans) AS c
    CROSS JOIN (VALUES ('hecho'), ('recibido')) AS s(sentido)
    LEFT JOIN bans AS b
        ON b.game_id = d.game_id AND b.equipo_id = d.equipo_id
        AND b.campeon = c.campeon AND b.sentido = s.sentido
    LEFT JOIN bans AS x
        ON x.game_id = d.game_id AND x.equipo_id = d.equipo_id
        AND x.campeon = c.campeon AND x.sentido <> s.sentido
    WHERE x.campeon IS NULL AND NOT list_contains(d.bloqueados, c.campeon)
    GROUP BY ALL
),
-- Los demás equipos: el total de la liga y el mes, menos el propio
comparados AS (
    SELECT
        *,
        sum(veces) OVER w - veces AS veces_otros,
        sum(posibles) OVER w - posibles AS posibles_otros
    FROM casos
    WINDOW w AS (PARTITION BY sentido, liga, mes, campeon)
)
SELECT
    sentido, equipo_id, campeon,
    sum(posibles)::INT AS posibles,
    sum(veces)::INT AS veces,
    sum(posibles * veces_otros / posibles_otros) AS esperado
FROM comparados
WHERE posibles_otros > 0
GROUP BY ALL;

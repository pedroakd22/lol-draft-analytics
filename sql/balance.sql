-- Games jugados y ganados, en total y por lado del mapa.
-- FILTER cuenta solo las filas que cumplen la condición.
SELECT
    equipo_id,
    count(*) AS games,
    count(*) FILTER (WHERE gano) AS ganados,
    count(*) FILTER (WHERE lado = 'blue') AS azul,
    count(*) FILTER (WHERE lado = 'blue' AND gano) AS azul_ganados,
    count(*) FILTER (WHERE lado = 'red') AS rojo,
    count(*) FILTER (WHERE lado = 'red' AND gano) AS rojo_ganados
FROM drafts
WHERE gano IS NOT NULL
GROUP BY equipo_id;

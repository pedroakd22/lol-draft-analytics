-- Los picks de los tres primeros games de cada serie en LCK y LEC, las dos ligas grandes con
-- datos antes y después de fearless. Solo series que llegaron al tercer game: así se comparan
-- los mismos equipos y los mismos días en el game 1, el 2 y el 3.
SELECT
    year(dia) AS anio, liga, series_id, game_id, game, campeon
FROM turnos
WHERE tipo = 'pick' AND liga IN ('LCK', 'LEC') AND game <= 3
QUALIFY count(DISTINCT game) OVER (PARTITION BY series_id) = 3
ORDER BY anio, liga, series_id, game, turno;

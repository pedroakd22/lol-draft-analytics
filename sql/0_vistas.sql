-- Vistas: consultas con nombre, para no repetirlas en los demás archivos.
-- `turnos` (una fila por pick o ban), `planteles` (quién jugó cada campeón) y
-- `puestos` (la posición de cada jugador) las carga src/fichas.py.

-- Un renglón por equipo y game
CREATE OR REPLACE VIEW drafts AS
SELECT DISTINCT
    game_id, equipo_id, rival_id, liga, lado, gano,
    date_trunc('month', dia) AS mes,
    string_split(bloqueados, '|') AS bloqueados   -- ya jugados en la serie (fearless)
FROM turnos;

-- Los picks, con el jugador que usó el campeón, su posición y el número de pick (1 a 5)
CREATE OR REPLACE VIEW picks AS
SELECT
    t.game_id, t.equipo_id, t.campeon, t.gano, p.jugador_id, u.jugador, u.puesto,
    row_number() OVER (PARTITION BY t.game_id, t.equipo_id ORDER BY t.turno) AS orden
FROM turnos AS t
JOIN planteles AS p USING (game_id, equipo_id, campeon)
JOIN puestos AS u USING (jugador_id)
WHERE t.tipo = 'pick';

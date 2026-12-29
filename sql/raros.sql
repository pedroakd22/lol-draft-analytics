-- Los campeones que casi nadie eligió en el año: una o dos veces, con quién y contra quién.
SELECT
    p.campeon, p.jugador, p.puesto, p.gano,
    t.equipo, t.rival, t.torneo, t.dia, t.game,
    count(*) OVER (PARTITION BY p.campeon)::INT AS veces
FROM picks AS p
JOIN turnos AS t USING (game_id, equipo_id, campeon)
QUALIFY veces <= 2
ORDER BY veces, max(t.dia) OVER (PARTITION BY p.campeon) DESC, p.campeon, t.dia DESC;

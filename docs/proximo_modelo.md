# Próxima versión del modelo

Una mejora programada, pero **todavía sin entrenar**: los términos de GRID (cláusula 8.3) piden permiso
escrito para usar sus datos en modelos de machine learning, y falta la respuesta. No hay ningún
resultado que mostrar. Acá está la idea y, escrito de antemano, qué tiene que pasar para adoptarla.

*Official Riot Esports Data powered by GRID. lol-draft-analytics and any product on it are not
endorsed or sponsored by Riot Games or GRID.*

## La idea

Hoy el modelo descubre las posiciones de rebote: aprendió que dos junglas casi nunca salen juntos.
La variante de `src/posiciones.py` se lo dice directo, con dos datos nuevos por campeón:

| Dato | Qué dice |
|---|---|
| `puesto_libre` | Chance de que el campeón vaya a una posición que al equipo le falta. En un ban, al rival |
| `puesto_flex` | Qué parte de sus games jugó fuera de su posición principal |

**Dónde podría ayudar:** con campeones poco usados, que es donde más falla (16 % de acierto). De esos hay
pocos partidos para saber con quién combinan, pero alcanza con saber en qué posición se juegan.

**Por qué podría no ayudar:** el modelo ya deduce buena parte de esto con las combinaciones.

## Qué se cuidó

- Las posiciones se vuelven a deducir cada mes, solo con partidos anteriores. Hay un test que cambia
  el futuro y comprueba que los datos no se mueven.
- Un campeón que se juega en dos posiciones deja las dos a medias, hasta que otro pick lo aclara.
- Está probado con drafts inventados, no con los reales. El comando se niega a entrenar si no se le
  avisa que el permiso está.

## La regla, escrita antes de ver resultados

1. Se compara con y sin posiciones, con los mismos ejemplos, en **junio y julio de 2026**.
2. Se adopta en picks o en bans si el top-5 mejora y **el rango del 95 % queda entero por encima de cero**.
3. Los partidos desde agosto **no se usan para decidir**: ya se miraron tres veces.
4. Si pasa, la prueba final es la **temporada 2027**, que nadie vio.
5. Si no pasa, se anota en [Obstáculos](obstaculos.md) y el modelo queda igual.

Escribir la regla antes evita elegir, sin darse cuenta, la que más conviene después de ver los números.

```powershell
.venv\Scripts\python.exe src\posiciones.py validar --con-permiso
```

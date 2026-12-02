# Experimentos reproducibles

Dos cosas se corren en lugares distintos:

| Qué | Dónde | Script |
|---|---|---|
| Entrenamientos nuevos (semillas y ablaciones) | PC con GPU NVIDIA | `experimentos/correr_experimentos.py` |
| Evaluación exacta (tabla de aperturas, partidas contra el rival perfecto) | Cualquier máquina con un compilador C (Mac: `xcode-select --install`) | `analisis/*.py` |

## 1. Entrenamientos en la GPU (Windows, PowerShell)

```
.\.venv\Scripts\Activate.ps1
cd experimentos
python correr_experimentos.py --grupo semillas --listar     # muestra lo que va a correr
python correr_experimentos.py --grupo semillas              # 4 semillas x 90 min  (~6 h)
python correr_experimentos.py --grupo ablacion              # 12 corridas x 30 min (~6 h)
```

- Es reanudable: si se corta, vuelve a correr el mismo comando y salta lo que ya terminó.
- No uses la PC para otra cosa pesada mientras entrena: los entrenamientos tienen un presupuesto de
  minutos, y si la GPU está ocupada hacen menos updates y la comparación deja de ser justa.
- Los logs quedan en `resultados/logs/` y los modelos en `modelos/`.

Al terminar, comprime `modelos/` y `resultados/logs/` y envíalos para correr el análisis exacto.

## 2. Análisis exacto (desde `analisis/`)

```
python tabla_aperturas.py                                    # una sola vez (~25 min); ya está en el repo
python evaluar_aperturas.py --agentes red:largo1_s2_final red:largo1_s2_final:sim
python partidas_exactas.py --agente red:largo1_final:sim --rival perfecto --partidas 1000
```

Formato de los agentes: `red:<modelo>` (1 forward), `red:<modelo>:sim` (promedio de 8 simetrías),
`aleatorio`, `heuristico`, `alfabeta:<profundidad>`, `perfecto`, `oracle:<segundos>`.

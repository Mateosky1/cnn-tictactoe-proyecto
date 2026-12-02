"""Precision EXACTA de cada agente en todas las posiciones de apertura (0 a 4 fichas).

Para cada una de las 10 660 posiciones distintas (salvo simetria) de tabla_aperturas.json,
se pregunta al agente su jugada y se compara con el valor teorico:
  - acierto: la jugada conserva el valor de la posicion (no convierte una victoria en tablas ni
    unas tablas en derrota);
  - posiciones "decisivas": aquellas donde existe al menos una jugada que empeora el valor
    (en las demas cualquier jugada es igual de buena y no discriminan).

Uso (desde analisis/):
    python evaluar_aperturas.py --agentes red:largo1_final red:largo1_final:sim heuristico alfabeta:2
    python evaluar_aperturas.py --checkpoints ../modelos/largo1_gen*.pt   (pura y simetrias de cada uno)
Salida: ../resultados/analisis/aperturas_<agente>.json y un resumen en pantalla.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
TABLA = os.path.join(ROOT, 'resultados', 'analisis', 'tabla_aperturas.json')


def evaluar(agente, tabla, rng):
    if hasattr(agente, 'lote'):
        jug = agente.lote([r['board'] for r in tabla], [r['player'] for r in tabla])
    else:
        jug = [agente(r['board'], r['player'], rng) for r in tabla]
    filas = []
    for r, m in zip(tabla, jug):
        vals = list(r['jugadas'].values())
        filas.append({'fichas': r['fichas'], 'valor': r['valor'],
                      'decisiva': min(vals) < r['valor'],
                      'acierto': r['jugadas'][str(int(m))] == r['valor']})
    return filas


def resumir(filas):
    def pct(fs):
        return round(100 * np.mean([f['acierto'] for f in fs]), 2) if fs else None
    dec = [f for f in filas if f['decisiva']]
    out = {'posiciones': len(filas), 'decisivas': len(dec),
           'precision_todas': pct(filas), 'precision_decisivas': pct(dec),
           'errores': int(sum(not f['acierto'] for f in filas)), 'por_fichas': {}}
    for n in sorted({f['fichas'] for f in filas}):
        fs = [f for f in dec if f['fichas'] == n]
        out['por_fichas'][n] = {'decisivas': len(fs), 'precision': pct(fs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agentes', nargs='*', default=[])
    ap.add_argument('--checkpoints', nargs='*', default=[], help='rutas .pt: se evaluan en modo pura y simetrias')
    ap.add_argument('--salida', default=os.path.join(ROOT, 'resultados', 'analisis', 'aperturas'))
    a = ap.parse_args()
    import jugadores
    tabla = json.load(open(TABLA))
    specs = list(a.agentes)
    for c in a.checkpoints:
        specs += [f'red:{c}', f'red:{c}:sim']
    os.makedirs(a.salida, exist_ok=True)
    rng = np.random.default_rng(0)
    for s in specs:
        ag = jugadores.construir(s)
        r = resumir(evaluar(ag, tabla, rng))
        r['agente'] = s
        nombre = re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.basename(s.replace(':sim', '_sim')))
        json.dump(r, open(os.path.join(a.salida, nombre + '.json'), 'w'), indent=1)
        print(f'{s:45s} precision decisivas {r["precision_decisivas"]:6.2f}%   todas {r["precision_todas"]:6.2f}%   '
              f'errores {r["errores"]}', flush=True)


if __name__ == '__main__':
    main()

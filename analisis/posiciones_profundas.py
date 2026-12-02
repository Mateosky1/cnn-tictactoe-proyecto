"""Precision EXACTA mas alla de la apertura: posiciones con 5 a 20 fichas.

La tabla de aperturas (tabla_aperturas.py) cubre todas las posiciones de 0 a 4 fichas. Aqui se
construye una muestra fija de posiciones mas profundas, independiente de las redes evaluadas,
y cada una se resuelve con el solver exacto:

  - fuente 'azar'      : partidas con jugadas uniformes al azar;
  - fuente 'plausible' : partidas donde cada jugada es del heuristico (ganar > bloquear > centro)
                         con probabilidad 0.7 y al azar con 0.3 (posiciones con sentido tactico).

Por cada numero de fichas y fuente se guardan `--por-celda` posiciones distintas salvo simetria,
no terminales. Despues se mide, igual que en evaluar_aperturas.py, el porcentaje de posiciones
decisivas en las que el agente conserva el valor teorico, y para las redes la calidad de la
cabeza de valor frente al valor exacto.

Uso (desde analisis/):
    python posiciones_profundas.py --construir
    python posiciones_profundas.py --agentes red:largo1_final red:largo1_final:sim heuristico alfabeta:4
Salidas: ../resultados/analisis/tabla_profunda.json y ../resultados/analisis/profundas/<agente>.json
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'app'))

from game_rules import EMPTY, P1, CELLS, BOARD_N, legal_moves, apply_move, game_over  # noqa: E402

TABLA = os.path.join(ROOT, 'resultados', 'analisis', 'tabla_profunda.json')
FICHAS = range(5, 21)
_IDX = np.arange(CELLS).reshape(BOARD_N, BOARD_N)
_SIM = [np.ascontiguousarray(f(np.rot90(_IDX, k))).reshape(-1) for k in range(4) for f in (lambda a: a, np.fliplr)]


def canonica(board):
    b = np.asarray(board)
    return min(tuple(int(x) for x in b[s]) for s in _SIM)


def _partida(fuente, rng, nprng, heur):
    """Devuelve las posiciones no terminales (board, player) de una partida de la fuente dada."""
    b, p, out = [EMPTY] * CELLS, P1, []
    while not game_over(b)[0]:
        out.append((list(b), p))
        if fuente == 'plausible' and rng.random() < 0.7:
            m = heur(b, p, nprng)
        else:
            m = rng.choice(legal_moves(b))
        b, p = apply_move(b, m, p), 3 - p
    return out


def construir(por_celda, seed):
    import solver
    from jugadores import Heuristico
    heur = Heuristico()
    tabla = []
    for fuente in ('azar', 'plausible'):
        rng, nprng = random.Random(f'{seed}-{fuente}'), np.random.default_rng(seed)
        vistos = {n: {} for n in FICHAS}
        intentos = 0
        while any(len(v) < por_celda for v in vistos.values()) and intentos < 400 * por_celda:
            intentos += 1
            for b, p in _partida(fuente, rng, nprng, heur):
                n = sum(x != EMPTY for x in b)
                if n in vistos and len(vistos[n]) < por_celda:
                    vistos[n].setdefault(canonica(b), (b, p))
        for n in FICHAS:
            for b, p in vistos[n].values():
                w = solver.move_wdl(b, p)
                jug = {str(m): int(w[m]) for m in legal_moves(b)}
                tabla.append({'board': b, 'player': p, 'fichas': n, 'fuente': fuente,
                              'valor': max(jug.values()), 'jugadas': jug})
            print(f'{fuente:10s} {n:2d} fichas: {len(vistos[n])} posiciones', flush=True)
    json.dump(tabla, open(TABLA, 'w'))
    print('guardado', TABLA, len(tabla))


def valores_red(agente, tabla):
    """Salida de la cabeza de valor (1 pasada) para cada posicion."""
    import torch
    from az_resnet_model import encode
    x = np.stack([encode(r['board'], r['player']) for r in tabla])
    with torch.no_grad():
        return agente.model(torch.from_numpy(x))[1].numpy().reshape(-1)


def evaluar(agente, tabla, rng):
    if hasattr(agente, 'lote'):
        jug = agente.lote([r['board'] for r in tabla], [r['player'] for r in tabla])
    else:
        jug = [agente(r['board'], r['player'], rng) for r in tabla]
    acierto = np.array([r['jugadas'][str(int(m))] == r['valor'] for r, m in zip(tabla, jug)])
    decisiva = np.array([min(r['jugadas'].values()) < r['valor'] for r in tabla])
    fichas = np.array([r['fichas'] for r in tabla])
    fuente = np.array([r['fuente'] for r in tabla])
    valor = np.array([r['valor'] for r in tabla])
    v = valores_red(agente, tabla) if hasattr(agente, 'model') else None

    def bloque(mask):
        d = mask & decisiva
        out = {'posiciones': int(mask.sum()), 'decisivas': int(d.sum()),
               'aciertos_decisivas': int(acierto[d].sum()),
               'precision_decisivas': round(100 * float(acierto[d].mean()), 2) if d.any() else None}
        if v is not None:
            out['valor_medio'] = {k: (round(float(v[mask & (valor == c)].mean()), 3) if (mask & (valor == c)).any() else None)
                                  for k, c in (('gana', 1), ('tablas', 0), ('pierde', -1))}
            # signo correcto entre posiciones ganadas y perdidas (sin umbrales ajustados)
            dd = mask & (valor != 0)
            out['signo_correcto'] = round(100 * float((np.sign(v[dd]) == valor[dd]).mean()), 2) if dd.any() else None
            out['error_abs_medio'] = round(float(np.abs(v[mask] - valor[mask]).mean()), 3)
        return out

    res = {'total': bloque(np.ones(len(tabla), bool)), 'por_fuente': {}, 'por_fichas': {}}
    for f in ('azar', 'plausible'):
        res['por_fuente'][f] = bloque(fuente == f)
        res['por_fuente'][f]['por_fichas'] = {int(n): bloque((fuente == f) & (fichas == n)) for n in FICHAS}
    for lo, hi in ((5, 8), (9, 12), (13, 16), (17, 20)):
        res['por_fichas'][f'{lo}-{hi}'] = bloque((fichas >= lo) & (fichas <= hi))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--construir', action='store_true')
    ap.add_argument('--por-celda', type=int, default=300)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--agentes', nargs='*', default=[])
    ap.add_argument('--salida', default=os.path.join(ROOT, 'resultados', 'analisis', 'profundas'))
    a = ap.parse_args()
    if a.construir:
        construir(a.por_celda, a.seed)
    if not a.agentes:
        return
    import jugadores
    tabla = json.load(open(TABLA))
    os.makedirs(a.salida, exist_ok=True)
    rng = np.random.default_rng(0)
    for s in a.agentes:
        r = evaluar(jugadores.construir(s), tabla, rng)
        r['agente'] = s
        nombre = re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.basename(s.replace(':sim', '_sim')))
        json.dump(r, open(os.path.join(a.salida, nombre + '.json'), 'w'), indent=1)
        t = r['total']
        print(f'{s:34s} decisivas {t["precision_decisivas"]:6.2f}% de {t["decisivas"]}   ' +
              '  '.join(f'{k}: {v["precision_decisivas"]}' for k, v in r['por_fichas'].items()) +
              (f'   signo valor {t["signo_correcto"]}%' if 'signo_correcto' in t else ''), flush=True)


if __name__ == '__main__':
    main()

"""Partidas de un agente contra un rival, con cada jugada del agente auditada por el solver exacto.

Ademas de victorias/empates/derrotas, mide lo que un rival con limite de tiempo no puede medir:
- el valor teorico de la posicion al empezar (las aperturas al azar ya pueden estar ganadas o perdidas);
- derrotas EVITABLES: perdidas desde una posicion que era tablas o ganada para el agente;
- ERRORES: jugadas del agente que empeoran el valor teorico (gana->tablas/pierde, tablas->pierde),
  separados por fase de la partida (cuantas fichas habia en el tablero).

Diseno igual al de evaluacion/partidas_vs_oracle.py: pares de partidas (el agente con cada color)
desde aperturas de 1-3 jugadas al azar que dependen solo de la semilla.

Uso (desde analisis/):
    python partidas_exactas.py --agente red:largo1_final:sim --rival perfecto --partidas 1000
    python partidas_exactas.py --agente heuristico --rival perfecto --partidas 1000
Salida: ../resultados/analisis/partidas/<agente>__vs__<rival>.json
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'app'))

from game_rules import EMPTY, P1, P2, CELLS, legal_moves, apply_move, game_over  # noqa: E402

FASES = [(1, 4), (5, 8), (9, 12), (13, 25)]   # fichas en el tablero ANTES de la jugada del agente


def apertura(seed, par):
    rng = random.Random(f'open-{seed}-{par}')
    n = rng.choice((1, 2, 3))
    b, p = [EMPTY] * CELLS, P1
    for _ in range(n):
        b = apply_move(b, rng.choice(legal_moves(b)), p)
        p = 3 - p
    return b, p


_W = {}


def _init(spec_a, spec_b):
    import jugadores
    _W['a'], _W['b'] = jugadores.construir(spec_a), jugadores.construir(spec_b)


def _partida(board, turno, a_es_x, rng):
    import solver
    a = P1 if a_es_x else P2
    v0 = solver.wdl(board, turno) * (1 if turno == a else -1)       # valor inicial para el agente
    jugadas_a = []
    t_a = 0.0
    while True:
        done, w = game_over(board)
        if done:
            break
        if turno == a:
            antes = solver.wdl(board, a)
            t0 = time.perf_counter()
            mv = _W['a'](board, a, rng)
            t_a += time.perf_counter() - t0
            nb = apply_move(board, mv, a)
            dn, ww = game_over(nb)
            despues = (1 if ww == a else 0) if dn else -solver.wdl(nb, 3 - a)
            jugadas_a.append((sum(x != EMPTY for x in board), antes, despues))
            board = nb
        else:
            board = apply_move(board, _W['b'](board, turno, rng), turno)
        turno = 3 - turno
    res = 'E' if w == 0 else ('V' if w == a else 'D')
    return {'resultado': res, 'valor_inicial': int(v0), 'jugadas': jugadas_a, 'seg_agente': t_a}


def _par(args):
    seed, k = args
    board, turno = apertura(seed, k)
    rng = np.random.default_rng(10_000 + k)
    out = []
    for a_es_x in (True, False):
        r = _partida(list(board), turno, a_es_x, rng)
        r['par'], r['a_es_x'] = k, a_es_x
        out.append(r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def resumir(partidas):
    n = len(partidas)
    c = {k: sum(p['resultado'] == k for p in partidas) for k in 'VED'}
    evitables = sum(p['resultado'] == 'D' and p['valor_inicial'] >= 0 for p in partidas)
    jug = [j for p in partidas for j in p['jugadas']]
    err = [j for j in jug if j[2] < j[1]]
    fases = {}
    for lo, hi in FASES:
        js = [j for j in jug if lo <= j[0] <= hi]
        e = sum(j[2] < j[1] for j in js)
        fases[f'{lo}-{hi}'] = {'jugadas': len(js), 'errores': e,
                               'pct_error': round(100 * e / len(js), 3) if js else None}
    return {'partidas': n, 'victorias': c['V'], 'empates': c['E'], 'derrotas': c['D'],
            'pct_derrotas': round(100 * c['D'] / n, 2), 'ic95_derrotas': wilson(c['D'], n),
            'derrotas_evitables': evitables, 'pct_derrotas_evitables': round(100 * evitables / n, 2),
            'ic95_evitables': wilson(evitables, n),
            'aperturas_ganadas': sum(p['valor_inicial'] == 1 for p in partidas),
            'aperturas_perdidas': sum(p['valor_inicial'] == -1 for p in partidas),
            'jugadas_agente': len(jug), 'errores': len(err),
            'pct_error_por_jugada': round(100 * len(err) / max(1, len(jug)), 3),
            'ic95_error_por_jugada': wilson(len(err), len(jug)),
            'partidas_con_algun_error': sum(any(j[2] < j[1] for j in p['jugadas']) for p in partidas),
            'errores_por_fase': fases,
            'ms_por_jugada_agente': round(1000 * sum(p['seg_agente'] for p in partidas) / max(1, len(jug)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agente', required=True)
    ap.add_argument('--rival', default='perfecto')
    ap.add_argument('--partidas', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=7000)
    ap.add_argument('--procesos', type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument('--salida', default=os.path.join(ROOT, 'resultados', 'analisis', 'partidas'))
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    limpio = lambda s: re.sub(r'[^A-Za-z0-9_.-]+', '_', os.path.basename(s.replace(':sim', '_sim')))
    ruta = os.path.join(a.salida, f'{limpio(a.agente)}__vs__{limpio(a.rival)}.json')
    t0 = time.time()
    tareas = [(a.seed, k) for k in range(a.partidas // 2)]
    partidas = []
    with mp.Pool(a.procesos, initializer=_init, initargs=(a.agente, a.rival)) as pool:
        for filas in pool.imap_unordered(_par, tareas, chunksize=2):
            partidas += filas
    r = resumir(partidas)
    r.update({'agente': a.agente, 'rival': a.rival, 'seed': a.seed, 'segundos': round(time.time() - t0)})
    json.dump({'resumen': r, 'partidas': partidas}, open(ruta, 'w'))
    print(json.dumps({k: v for k, v in r.items() if k != 'errores_por_fase'}, ensure_ascii=False))
    print('errores por fase:', r['errores_por_fase'])


if __name__ == '__main__':
    mp.freeze_support()
    main()

"""Tabla EXACTA de todas las posiciones de apertura (0 a 4 fichas) con su valor teorico.

Para cada posicion distinta salvo simetria (10 660 en total) guarda el valor con juego
perfecto y el valor de cada jugada posible. Con esta tabla se mide, sin muestreo, que tan
bien juega cualquier agente en la apertura (que es donde la red comete casi todos sus errores).

Uso (desde analisis/):
    python tabla_aperturas.py --procesos 4           # tarda ~1 h con 2 nucleos; se guarda y se reanuda
Salida: ../resultados/analisis/tabla_aperturas.json
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
SALIDA = os.path.join(ROOT, 'resultados', 'analisis', 'tabla_aperturas.json')

_IDX = np.arange(25).reshape(5, 5)
SIMETRIAS = [np.ascontiguousarray(f(np.rot90(_IDX, k))).reshape(-1) for k in range(4) for f in (lambda a: a, np.fliplr)]


def canonica(board):
    b = np.asarray(board)
    return min(tuple(int(v) for v in b[s]) for s in SIMETRIAS)


def posiciones(max_fichas=4):
    """Todas las posiciones legales con 0..max_fichas fichas (X mueve primero), una por clase de simetria."""
    out = []
    for n in range(max_fichas + 1):
        nx, no = (n + 1) // 2, n // 2
        vistas = set()
        for xs in itertools.combinations(range(25), nx):
            resto = [i for i in range(25) if i not in xs]
            for os_ in itertools.combinations(resto, no):
                b = [0] * 25
                for i in xs:
                    b[i] = 1
                for i in os_:
                    b[i] = 2
                vistas.add(canonica(b))
        out += [(list(b), 1 if n % 2 == 0 else 2, n) for b in sorted(vistas)]
    return out


def _resolver(item):
    import solver
    board, player, n = item
    mw = solver.move_wdl(board, player)
    legales = [i for i in range(25) if board[i] == 0]
    return {'board': board, 'player': player, 'fichas': n,
            'valor': int(max(mw[i] for i in legales)),
            'jugadas': {str(i): int(mw[i]) for i in legales}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-fichas', type=int, default=4)
    ap.add_argument('--procesos', type=int, default=max(1, (os.cpu_count() or 2)))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    tabla = json.load(open(SALIDA)) if os.path.exists(SALIDA) else []
    hechas = {(tuple(r['board']), r['player']) for r in tabla}
    todas = posiciones(a.max_fichas)
    pend = [p for p in todas if (tuple(p[0]), p[1]) not in hechas]
    print(f'{len(todas)} posiciones canonicas; faltan {len(pend)}', flush=True)
    t0 = time.time()
    with mp.Pool(a.procesos) as pool:
        for k, r in enumerate(pool.imap_unordered(_resolver, pend, chunksize=4), 1):
            tabla.append(r)
            if k % 200 == 0 or k == len(pend):
                json.dump(tabla, open(SALIDA, 'w'))
                print(f'  {k}/{len(pend)}  {time.time() - t0:.0f}s', flush=True)
    json.dump(tabla, open(SALIDA, 'w'))
    from collections import Counter
    c = Counter((r['fichas'], r['valor']) for r in tabla)
    print('valor por numero de fichas (para quien mueve):', dict(sorted(c.items())))


if __name__ == '__main__':
    main()

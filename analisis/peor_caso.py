"""Peor caso EXACTO de la red en la apertura, contra un adversario que elige sus jugadas a proposito.

La red es determinista (argmax), asi que se puede recorrer TODO lo que un rival puede intentar.
Con la tabla exacta de aperturas (hasta 4 fichas) se enumeran todas las lineas de las dos primeras
jugadas libres del adversario y se cuenta en cuantas la red, por un error propio, queda en una
posicion teoricamente PERDIDA (el adversario gana por la fuerza desde ahi, juegue lo que juegue la red).

  red con O: X juega a (25 opciones), la red responde, X juega b (23), la red responde  -> 575 lineas
  red con X: la red abre, O juega a (24), la red responde, O juega b (22), la red responde -> 528 lineas

Uso (desde analisis/):  python peor_caso.py --modelos largo1_final largo1_s2_final ...
Salida: ../resultados/analisis/peor_caso.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from tabla_aperturas import SIMETRIAS, SALIDA as TABLA  # noqa: E402
import jugadores  # noqa: E402

T = {(tuple(r['board']), r['player']): r for r in json.load(open(TABLA))}


def consulta(board, player):
    """(valor de la posicion, funcion jugada_real -> valor de esa jugada), via la forma canonica."""
    b = np.asarray(board)
    for s in SIMETRIAS:
        r = T.get((tuple(int(v) for v in b[s]), player))
        if r is not None:
            inv = {int(c): i for i, c in enumerate(s)}        # casilla real -> indice en la vista
            return r['valor'], (lambda m: r['jugadas'][str(inv[int(m)])])
    raise KeyError('posicion fuera de la tabla')


def analizar(red):
    out = {}
    for lado in ('O', 'X'):
        lineas = perdidas = errores = 0
        ejemplo = None
        raiz = [0] * 25
        yo = 2 if lado == 'O' else 1
        primeras = [raiz]
        if lado == 'X':                                       # la red abre
            b = list(raiz); b[int(red(b, 1))] = 1; primeras = [b]
        for b0 in primeras:
            for a in [i for i in range(25) if b0[i] == 0]:
                b1 = list(b0); b1[a] = 3 - yo
                v, val = consulta(b1, yo)
                m = int(red(b1, yo)); v1 = val(m)
                b2 = list(b1); b2[m] = yo
                for c in [i for i in range(25) if b2[i] == 0]:
                    lineas += 1
                    if v1 < 0:                                # ya quedo perdida con la primera respuesta
                        perdidas += 1; errores += 1
                        ejemplo = ejemplo or [a, m]
                        continue
                    b3 = list(b2); b3[c] = 3 - yo
                    v3, val3 = consulta(b3, yo)
                    m3 = int(red(b3, yo)); v4 = val3(m3)
                    if v4 < v3:
                        errores += 1
                    if v3 >= 0 and v4 < 0:
                        perdidas += 1
                        ejemplo = ejemplo or [a, m, c, m3]
        out[lado] = {'lineas': lineas, 'con_error': errores, 'red_queda_perdida': perdidas,
                     'pct_perdida': round(100 * perdidas / lineas, 2), 'ejemplo': ejemplo}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelos', nargs='+', default=['largo1_final'])
    a = ap.parse_args()
    ruta = os.path.join(ROOT, 'resultados', 'analisis', 'peor_caso.json')
    res = json.load(open(ruta)) if os.path.exists(ruta) else {}
    for m in a.modelos:
        for sim in (False, True):
            red = jugadores.construir(f'red:{m}' + (':sim' if sim else ''))
            r = analizar(red)
            res[m + ('_sim' if sim else '')] = r
            print(m, 'sim' if sim else 'pura', {k: (v['red_queda_perdida'], v['lineas']) for k, v in r.items()}, flush=True)
            json.dump(res, open(ruta, 'w'), indent=1)


if __name__ == '__main__':
    main()

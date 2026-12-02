"""Interfaz en Python del solver exacto de 4 en raya (solver.c), en 5x5 o, con TABLERO_N=6, en 6x6.

SOLO PARA EVALUAR: el entrenamiento y la inferencia de la red nunca importan este modulo.
La biblioteca se compila sola la primera vez (gcc o clang; en Mac: `xcode-select --install`;
en Windows: gcc de MSYS2/MinGW en el PATH).

Convenciones: `board` es una lista de 25 enteros (0 vacia, 1 = X, 2 = O); `player` es 1 o 2.
Valores WDL: +1 gana, 0 tablas, -1 pierde, siempre desde el punto de vista de `player`
con juego perfecto de ambos lados.
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.platform == 'darwin':
    LIB = os.path.join(HERE, 'libsolver.dylib')
elif os.name == 'nt':
    LIB = os.path.join(HERE, 'solver.dll')
else:
    LIB = os.path.join(HERE, 'libsolver.so')

if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(os.path.join(HERE, 'solver.c')):
    cc = 'clang' if sys.platform == 'darwin' else 'gcc'
    subprocess.check_call([cc, '-O3', '-shared', '-fPIC', '-o', LIB, os.path.join(HERE, 'solver.c')])

_L = ctypes.CDLL(LIB)
_U64, _I = ctypes.c_uint64, ctypes.c_int
_L.init.argtypes = [_I, _I]
_L.solve.argtypes = _L.solve_wdl.argtypes = [_U64, _U64]
_L.move_values.argtypes = _L.move_wdl.argtypes = [_U64, _U64, ctypes.POINTER(_I)]
_L.timed_move.argtypes = [_U64, _U64, ctypes.c_double, ctypes.POINTER(_I)]
_L.depth_move.argtypes = [_U64, _U64, _I, ctypes.POINTER(_I)]
_L.get_nodes.restype = ctypes.c_longlong
sys.path.insert(0, os.path.join(HERE, '..', 'app'))
from game_rules import BOARD_N, CELLS  # noqa: E402

_L.init(BOARD_N, 4)


def bits(board, p):
    return sum(1 << i for i, v in enumerate(board) if v == p)


def wdl(board, player):
    """Valor teorico (+1/0/-1) de la posicion para el jugador que mueve."""
    return _L.solve_wdl(bits(board, player), bits(board, 3 - player))


def value(board, player):
    """Valor exacto con distancia: +(100 - fichas al final) si gana, -(...) si pierde, 0 tablas."""
    return _L.solve(bits(board, player), bits(board, 3 - player))


def move_wdl(board, player):
    """Valor WDL de cada jugada (25 enteros; -9 en casillas ocupadas)."""
    out = (_I * CELLS)()
    _L.move_wdl(bits(board, player), bits(board, 3 - player), out)
    return np.array(out[:])


def move_values(board, player):
    """Valor exacto con distancia de cada jugada (-9999 en casillas ocupadas)."""
    out = (_I * CELLS)()
    _L.move_values(bits(board, player), bits(board, 3 - player), out)
    return np.array(out[:])


def depth_move(board, player, depth):
    """Jugada de un alfa-beta de profundidad fija con heuristica en las hojas."""
    info = (_I * 3)()
    return _L.depth_move(bits(board, player), bits(board, 3 - player), depth, info)


def timed_move(board, player, seconds):
    """Jugada de un alfa-beta con profundizacion iterativa y limite de tiempo."""
    info = (_I * 3)()
    m = _L.timed_move(bits(board, player), bits(board, 3 - player), seconds, info)
    return m, info[0], info[1], info[2]

"""Jugadores para el analisis: la red (pura o con simetrias) y los rivales de referencia.

Todos tienen la misma forma: jugador(board, player, rng) -> casilla (0..24).
Solo la red y los rivales simples se usan para medir; el perfecto y el alfa-beta usan el solver.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'app'))
sys.path.insert(0, HERE)

from game_rules import CELLS, BOARD_N, legal_moves, immediate_wins  # noqa: E402

_CENTRO = BOARD_N // 2


class Red:
    """La red neuronal tal como juega en el proyecto (app/inferencia.py). Sin busqueda."""

    def __init__(self, ruta, simetrias=False):
        import torch
        torch.set_num_threads(1)
        from az_resnet_model import load_checkpoint
        self.model, _ = load_checkpoint(ruta)
        self.simetrias = simetrias
        self.nombre = os.path.basename(ruta).replace('.pt', '') + (' (sim)' if simetrias else ' (pura)')

    def __call__(self, board, player, rng=None):
        from inferencia import jugada_red
        return jugada_red(self.model, board, player, self.simetrias)

    def lote(self, boards, players):
        """Jugadas para muchos tableros a la vez (mismo resultado que llamar una por una)."""
        import torch
        from az_resnet_model import encode
        from inferencia import SIMETRIAS
        x = np.stack([encode(b, p) for b, p in zip(boards, players)])          # (n,3,5,5)
        legal = np.stack([np.asarray(b) == 0 for b in boards])                  # (n,25)
        with torch.no_grad():
            if not self.simetrias:
                lg = self.model(torch.from_numpy(x))[0].numpy().astype(np.float64)
                punt = lg
            else:
                n = len(boards)
                xf = x.reshape(n, 3, CELLS)
                vistas = np.stack([xf[:, :, s] for s in SIMETRIAS], 1).reshape(n * 8, 3, BOARD_N, BOARD_N)
                lp = torch.log_softmax(self.model(torch.from_numpy(np.ascontiguousarray(vistas)))[0], 1)
                lp = lp.numpy().reshape(n, 8, CELLS)
                punt = np.zeros((n, CELLS))
                for k, s in enumerate(SIMETRIAS):
                    punt[:, s] += lp[:, k]
        punt = np.where(legal, punt, -np.inf)
        return punt.argmax(1)


class Aleatorio:
    nombre = 'Aleatorio'

    def __call__(self, board, player, rng):
        return int(rng.choice(legal_moves(board)))


class Heuristico:
    """Regla fija: ganar si se puede; si no, bloquear; si no, la casilla mas cercana al centro."""
    nombre = 'Heuristico (ganar > bloquear > centro)'

    def __call__(self, board, player, rng):
        g = immediate_wins(board, player)
        if g:
            return int(rng.choice(g))
        b = immediate_wins(board, 3 - player)
        if b:
            return int(rng.choice(b))
        leg = legal_moves(board)
        d = [abs(i // BOARD_N - _CENTRO) + abs(i % BOARD_N - _CENTRO) for i in leg]
        mejores = [m for m, x in zip(leg, d) if x == min(d)]
        return int(rng.choice(mejores))


class AlfaBeta:
    """Alfa-beta de profundidad fija con heuristica de lineas abiertas en las hojas."""

    def __init__(self, profundidad):
        self.p = profundidad
        self.nombre = f'Alfa-beta profundidad {profundidad}'

    def __call__(self, board, player, rng):
        import solver
        return int(solver.depth_move(board, player, self.p))


class Perfecto:
    """Juego perfecto (solver exacto). Si gana, gana lo antes posible; si pierde, resiste lo maximo;
    si es tablas, elige al azar entre las jugadas que mantienen las tablas."""
    nombre = 'Perfecto (solver exacto)'

    def __call__(self, board, player, rng):
        import solver
        w = solver.move_wdl(board, player)
        mejor = w.max()
        if mejor != 0:
            v = solver.move_values(board, player)
            cand = np.nonzero(v == v.max())[0]
        else:
            cand = np.nonzero(w == 0)[0]
        return int(rng.choice(cand))


class OracleProyecto:
    """El Oracle del proyecto (evaluacion/oracle_minimax.py) con su limite de tiempo."""

    def __init__(self, segundos):
        sys.path.insert(0, os.path.join(ROOT, 'evaluacion'))
        from oracle_minimax import OracleMinimax
        self.o, self.t = OracleMinimax(), segundos
        self.nombre = f'Oracle {segundos:g} s'

    def __call__(self, board, player, rng):
        return int(self.o.select(board, player, time_limit_s=self.t).move)


def construir(spec):
    """Crea un jugador a partir de un texto: 'red:<ruta>[:sim]', 'aleatorio', 'heuristico',
    'alfabeta:<prof>', 'perfecto', 'oracle:<seg>'."""
    if spec.startswith('red:'):
        cuerpo, sim = spec[4:], spec.endswith(':sim')
        if sim:
            cuerpo = cuerpo[:-4]
        ruta = cuerpo if cuerpo.endswith('.pt') else os.path.join(ROOT, 'modelos', cuerpo + '.pt')
        return Red(ruta, simetrias=sim)
    partes = spec.split(':')
    tipo = partes[0]
    if tipo == 'aleatorio':
        return Aleatorio()
    if tipo == 'heuristico':
        return Heuristico()
    if tipo == 'alfabeta':
        return AlfaBeta(int(partes[1]))
    if tipo == 'perfecto':
        return Perfecto()
    if tipo == 'oracle':
        return OracleProyecto(float(partes[1]))
    raise ValueError(spec)

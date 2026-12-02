"""Punto de comparacion CON busqueda: la misma red + MCTS (PUCT) al jugar.

NO es el metodo del proyecto (la red del proyecto juega sin busqueda). Sirve solo para responder en
el estudio: cuanto se ganaria si a la misma red se le anadiera busqueda al estilo AlphaZero?
La red no se reentrena: se usan su politica (priors) y su cabeza de valor (evaluacion de hojas).

Mide el acierto exacto en una muestra fija de posiciones decisivas de la tabla de aperturas.

Uso (desde analisis/):  python mcts_referencia.py --modelo largo1_final --sims 50 200 800 --muestra 1000
Salida: ../resultados/analisis/mcts_<modelo>.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'app'))
TABLA = os.path.join(ROOT, 'resultados', 'analisis', 'tabla_aperturas.json')

from game_rules import legal_moves, apply_move, game_over  # noqa: E402

C_PUCT = 1.5


class MCTS:
    def __init__(self, model):
        import torch
        from az_resnet_model import encode
        self.torch, self.encode, self.model = torch, encode, model
        self.nodos = {}

    def _expandir(self, board, player):
        """Evalua la posicion con la red: priors sobre jugadas legales y valor para quien mueve."""
        with self.torch.no_grad():
            lg, v = self.model(self.torch.from_numpy(self.encode(board, player)[None]))
        leg = legal_moves(board)
        z = lg[0, leg].numpy().astype(np.float64)
        p = np.exp(z - z.max()); p /= p.sum()
        nodo = {'leg': leg, 'P': p, 'N': np.zeros(len(leg)), 'W': np.zeros(len(leg))}
        self.nodos[(tuple(board), player)] = nodo
        return float(v[0])

    def _simular(self, board, player):
        """Devuelve el valor de `board` para `player` (quien mueve)."""
        done, w = game_over(board)
        if done:
            return 0.0 if w == 0 else -1.0          # si alguien gano, fue el rival con la jugada anterior
        nodo = self.nodos.get((tuple(board), player))
        if nodo is None:
            return self._expandir(board, player)
        n = nodo['N']
        q = np.where(n > 0, nodo['W'] / np.maximum(n, 1), 0.0)
        u = C_PUCT * nodo['P'] * math.sqrt(n.sum() + 1) / (1 + n)
        k = int(np.argmax(q + u))
        v = -self._simular(apply_move(board, nodo['leg'][k], player), 3 - player)
        nodo['N'][k] += 1
        nodo['W'][k] += v
        return v

    def jugada(self, board, player, sims):
        self.nodos = {}
        self._expandir(board, player)
        for _ in range(sims):
            self._simular(board, player)
        nodo = self.nodos[(tuple(board), player)]
        return int(nodo['leg'][int(np.argmax(nodo['N']))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', default='largo1_final')
    ap.add_argument('--sims', nargs='+', type=int, default=[50, 200, 800])
    ap.add_argument('--muestra', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from az_resnet_model import load_checkpoint
    from inferencia import jugada_red
    model, _ = load_checkpoint(os.path.join(ROOT, 'modelos', a.modelo + '.pt'))
    tabla = [r for r in json.load(open(TABLA)) if min(r['jugadas'].values()) < r['valor']]
    rng = np.random.default_rng(a.seed)
    muestra = [tabla[i] for i in rng.choice(len(tabla), a.muestra, replace=False)]
    ruta = os.path.join(ROOT, 'resultados', 'analisis', f'mcts_{a.modelo}.json')
    res = json.load(open(ruta)) if os.path.exists(ruta) else {}
    ok = sum(r['jugadas'][str(jugada_red(model, r['board'], r['player']))] == r['valor'] for r in muestra)
    res['0'] = {'precision': round(100 * ok / len(muestra), 2), 'n': len(muestra)}
    print('sin busqueda', res['0'], flush=True)
    m = MCTS(model)
    for s in a.sims:
        t0 = time.time()
        ok = sum(r['jugadas'][str(m.jugada(r['board'], r['player'], s))] == r['valor'] for r in muestra)
        res[str(s)] = {'precision': round(100 * ok / len(muestra), 2), 'n': len(muestra),
                       'ms_por_jugada': round(1000 * (time.time() - t0) / len(muestra), 1)}
        print(s, 'simulaciones', res[str(s)], flush=True)
        prev = json.load(open(ruta)) if os.path.exists(ruta) else {}
        prev.update(res); json.dump(prev, open(ruta, 'w'), indent=1)


if __name__ == '__main__':
    main()

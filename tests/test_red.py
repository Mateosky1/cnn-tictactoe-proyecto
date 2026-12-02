"""La red: forma de la salida, jugadas legales, equivarianza del modo simetrias y pureza."""
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

MODELO = os.path.join(ROOT, 'modelos', 'largo1_final.pt')
necesita_modelo = pytest.mark.skipif(not os.path.exists(MODELO), reason='falta modelos/largo1_final.pt')


def _posiciones(n, seed=0):
    from game_rules import EMPTY, P1, apply_move, game_over, legal_moves
    rng, out = random.Random(seed), []
    while len(out) < n:
        b, p = [EMPTY] * 25, P1
        for _ in range(rng.randint(0, 14)):
            b, p = apply_move(b, rng.choice(legal_moves(b)), p), 3 - p
            if game_over(b)[0]:
                break
        else:
            out.append((b, p))
    return out


def test_simetrias_son_las_8_permutaciones_del_cuadrado():
    from inferencia import SIMETRIAS
    assert len(SIMETRIAS) == 8
    assert len({tuple(s) for s in SIMETRIAS}) == 8
    assert all(sorted(s) == list(range(25)) for s in SIMETRIAS)


@necesita_modelo
def test_red_tiene_392126_parametros_y_juega_legal():
    from az_resnet_model import load_checkpoint
    from inferencia import jugada_red
    model, _ = load_checkpoint(MODELO)
    assert sum(p.numel() for p in model.parameters()) == 392_126
    for b, p in _posiciones(100):
        for sim in (False, True):
            assert b[jugada_red(model, b, p, sim)] == 0


@necesita_modelo
def test_modo_simetrias_es_equivariante():
    """Girar o reflejar el tablero gira o refleja la jugada elegida."""
    from az_resnet_model import load_checkpoint
    from inferencia import SIMETRIAS, jugada_red
    model, _ = load_checkpoint(MODELO)
    for b, p in _posiciones(40, seed=1):
        m = jugada_red(model, b, p, True)
        # en un tablero simetrico hay casillas equivalentes (empate exacto): cualquiera vale
        equivalentes = {int(t[m]) for t in SIMETRIAS if [b[i] for i in t] == b}
        for s in SIMETRIAS:
            girado = [b[i] for i in s]
            assert int(s[jugada_red(model, girado, p, True)]) in equivalentes


@necesita_modelo
def test_lote_igual_que_una_por_una():
    import jugadores
    for spec in ('red:largo1_final', 'red:largo1_final:sim'):
        red = jugadores.construir(spec)
        pos = _posiciones(60, seed=2)
        lote = red.lote([b for b, _ in pos], [p for _, p in pos])
        assert list(lote) == [red(b, p) for b, p in pos]


def test_auditoria_de_pureza():
    """El entrenamiento y la inferencia no importan ni el solver ni ninguna busqueda."""
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'training', 'AUDIT_AZ_NOSEARCH_RESNET.py')],
                       cwd=os.path.join(ROOT, 'training'), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

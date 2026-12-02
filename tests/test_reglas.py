"""Reglas del juego (5x5, 4 en linea)."""
import random

from game_rules import CELLS, EMPTY, LINES, P1, P2, apply_move, game_over, immediate_wins, legal_moves


def test_hay_28_lineas_ganadoras():
    assert len(LINES) == 28 and len(set(LINES)) == 28
    assert all(len(l) == 4 for l in LINES)


def test_cada_linea_gana_y_solo_al_completarse():
    for linea in LINES:
        b = [EMPTY] * CELLS
        for i in linea[:3]:
            b = apply_move(b, i, P1)
        assert game_over(b) == (False, None)
        assert linea[3] in immediate_wins(b, P1)
        assert game_over(apply_move(b, linea[3], P1)) == (True, P1)


def test_jugada_ilegal_falla():
    b = apply_move([EMPTY] * CELLS, 12, P1)
    try:
        apply_move(b, 12, P2)
    except ValueError:
        return
    raise AssertionError('se acepto una casilla ocupada')


def test_partidas_al_azar_terminan_bien():
    rng = random.Random(0)
    for _ in range(200):
        b, p = [EMPTY] * CELLS, P1
        while not game_over(b)[0]:
            b, p = apply_move(b, rng.choice(legal_moves(b)), p), 3 - p
        fin, g = game_over(b)
        assert fin and g in (0, P1, P2)
        if g == 0:
            assert EMPTY not in b

"""El solver exacto contra fuerza bruta y contra resultados conocidos."""
import functools
import random

import pytest

try:
    import solver
except Exception as e:                                  # sin gcc/clang no se puede compilar solver.c
    pytest.skip(f'no se pudo compilar el solver: {e}', allow_module_level=True)


def _lineas(n, k):
    out = []
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                rr, cc = r + dr * (k - 1), c + dc * (k - 1)
                if 0 <= rr < n and 0 <= cc < n:
                    out.append(tuple((r + dr * j) * n + c + dc * j for j in range(k)))
    return out


def _fuerza_bruta(n, k):
    lineas = _lineas(n, k)

    @functools.lru_cache(maxsize=None)
    def valor(me, op):
        if any(all(op >> i & 1 for i in l) for l in lineas):
            return -1
        libres = [i for i in range(n * n) if not (me | op) >> i & 1]
        if not libres:
            return 0
        return max(-valor(op, me | 1 << i) for i in libres)
    return valor


@pytest.fixture
def tablero(request):
    n, k = request.param
    solver._L.init(n, k)
    yield n, k
    solver._L.init(5, 4)


@pytest.mark.parametrize('tablero', [(3, 3), (4, 3), (4, 4)], indirect=True)
def test_coincide_con_fuerza_bruta(tablero):
    n, k = tablero
    bruta = _fuerza_bruta(n, k)
    rng = random.Random(n * 10 + k)
    lineas = _lineas(n, k)
    probadas = 0
    while probadas < 150:
        fichas = rng.randint(0 if n == 3 else 6, n * n - 1)
        celdas = rng.sample(range(n * n), fichas)
        x = sum(1 << c for c in celdas[: (fichas + 1) // 2])
        o = sum(1 << c for c in celdas[(fichas + 1) // 2:])
        if any(all(b >> i & 1 for i in l) for l in lineas for b in (x, o)):
            continue
        me, op = (x, o) if fichas % 2 == 0 else (o, x)
        assert solver._L.solve_wdl(me, op) == bruta(me, op)
        probadas += 1


def test_tres_en_raya_es_tablas(tablero=None):
    solver._L.init(3, 3)
    try:
        assert solver._L.solve_wdl(0, 0) == 0
    finally:
        solver._L.init(5, 4)


def test_554_es_tablas_y_jugadas_coherentes():
    vacio = [0] * 25
    assert solver.wdl(vacio, 1) == 0
    rng = random.Random(3)
    for _ in range(40):
        b = [0] * 25
        for j, c in enumerate(rng.sample(range(25), rng.randint(8, 16))):
            b[c] = 1 + j % 2
        from game_rules import game_over
        if game_over(b)[0]:
            continue
        p = 1 if b.count(1) == b.count(2) else 2
        w = solver.move_wdl(b, p)
        assert max(v for v in w if v != -9) == solver.wdl(b, p)
        assert all((v == -9) == (b[i] != 0) for i, v in enumerate(w))


def test_664_gana_el_primer_jugador():
    """El segundo juego del proyecto: en 6x6 con 4 en linea gana quien empieza."""
    solver._L.init(6, 4)
    try:
        assert solver._L.solve_wdl(0, 0) == 1
    finally:
        solver._L.init(5, 4)

"""Exporta la red y la tabla exacta de aperturas para la demo web (carpeta web/).

Genera:
  web/red.js        pesos de la red en base64 (float32) + forma de cada tensor + las 8 simetrias
  web/aperturas.js  tabla exacta de 0 a 4 fichas: tablero canonico -> valor de cada jugada
  web/referencia.json  salidas de PyTorch y del solver en C para comprobar el JavaScript (prueba_nucleo.js)

Uso (desde analisis/):  python exportar_web.py --modelo largo1_final
"""
import argparse
import base64
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'app'))
WEB = os.path.join(ROOT, 'web')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', default='largo1_final')
    a = ap.parse_args()
    import torch
    import solver
    from az_resnet_model import load_checkpoint
    from game_rules import apply_move, game_over, legal_moves
    from inferencia import SIMETRIAS, analizar

    model, _ = load_checkpoint(os.path.join(ROOT, 'modelos', a.modelo + '.pt'))
    sd = model.state_dict()
    forma, trozos, pos = {}, [], 0
    for k, v in sd.items():
        x = v.numpy().astype('<f4').reshape(-1)
        forma[k] = {'forma': list(v.shape), 'inicio': pos}
        trozos.append(x)
        pos += x.size
    datos = base64.b64encode(np.concatenate(trozos).tobytes()).decode()
    meta = {'modelo': a.modelo, 'canales': model.channels, 'bloques': model.blocks_count,
            'parametros': pos, 'tensores': forma, 'simetrias': [[int(i) for i in s] for s in SIMETRIAS]}
    with open(os.path.join(WEB, 'red.js'), 'w') as f:
        f.write('// Generado por analisis/exportar_web.py. No editar.\n')
        f.write('var RED_META = ' + json.dumps(meta) + ';\nvar RED_B64 = "' + datos + '";\n')
        f.write('if (typeof module !== "undefined") module.exports = {RED_META, RED_B64};\n')

    tabla = json.load(open(os.path.join(ROOT, 'resultados', 'analisis', 'tabla_aperturas.json')))
    letra = {1: 'w', 0: 'd', -1: 'l'}
    comp = {''.join(map(str, r['board'])): ''.join(letra[r['jugadas'][str(i)]] if str(i) in r['jugadas'] else '-'
                                                   for i in range(25)) for r in tabla}
    with open(os.path.join(WEB, 'aperturas.js'), 'w') as f:
        f.write('// Generado por analisis/exportar_web.py: tablero canonico (0 vacia, 1 X, 2 O) -> valor exacto de cada\n'
                '// jugada para quien mueve (w gana, d tablas, l pierde, - ocupada). No editar.\n')
        f.write('var APERTURAS = ' + json.dumps(comp, separators=(',', ':')) + ';\n')
        f.write('if (typeof module !== "undefined") module.exports = {APERTURAS};\n')

    rng, casos = random.Random(0), []
    while len(casos) < 120:
        b, p = [0] * 25, 1
        for _ in range(rng.randint(0, 16)):
            b, p = apply_move(b, rng.choice(legal_moves(b)), p), 3 - p
            if game_over(b)[0]:
                break
        else:
            caso = {'board': b, 'player': p}
            for sim in (False, True):
                r = analizar(model, b, p, sim)
                caso['sim' if sim else 'pura'] = {'jugada': r['jugada'], 'valor': r['valor'],
                                                  'probs': [round(float(x), 6) for x in r['probs']]}
            if sum(x != 0 for x in b) >= 7 or len(casos) % 6 == 0:
                caso['wdl'] = [int(x) for x in solver.move_wdl(b, p)]
            casos.append(caso)
    json.dump(casos, open(os.path.join(WEB, 'referencia.json'), 'w'))
    print('web/red.js', round(os.path.getsize(os.path.join(WEB, 'red.js')) / 1e6, 2), 'MB;  aperturas', len(comp),
          ' casos de referencia', len(casos))


if __name__ == '__main__':
    main()

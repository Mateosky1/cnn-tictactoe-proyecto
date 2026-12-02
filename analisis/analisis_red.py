"""Que sabe la red sobre el valor real del juego? Compara sus dos cabezas con la verdad exacta.

Sobre las 10 660 posiciones de apertura de tabla_aperturas.json:
  - cabeza de VALOR: su prediccion V(s) frente al valor teorico (gana / tablas / pierde);
  - cabeza de POLITICA: cuanta probabilidad pone en jugadas que conservan el valor.

Uso (desde analisis/):  python analisis_red.py --modelos largo1_gen500 largo1_final
Salida: ../resultados/analisis/red_<modelo>.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'app'))
TABLA = os.path.join(ROOT, 'resultados', 'analisis', 'tabla_aperturas.json')


def analizar(nombre, tabla):
    import torch
    from az_resnet_model import load_checkpoint, encode
    model, _ = load_checkpoint(os.path.join(ROOT, 'modelos', nombre + '.pt'))
    x = np.stack([encode(r['board'], r['player']) for r in tabla])
    with torch.no_grad():
        lg, v = model(torch.from_numpy(x))
    lg, v = lg.numpy().astype(np.float64), v.numpy()
    out = {'modelo': nombre, 'valor_por_clase': {}, 'masa_optima': {}}
    vals = np.array([r['valor'] for r in tabla])
    for c, nom in ((1, 'gana'), (0, 'tablas'), (-1, 'pierde')):
        sel = v[vals == c]
        out['valor_por_clase'][nom] = {'n': int(len(sel)), 'media': float(sel.mean()), 'sd': float(sel.std()),
                                       'p10': float(np.percentile(sel, 10)), 'p90': float(np.percentile(sel, 90))}
    # clasificacion de 3 clases con umbrales simetricos elegidos en la propia tabla (solo descriptivo)
    mejor = (0, None)
    for t in np.linspace(0.05, 0.9, 35):
        pred = np.where(v > t, 1, np.where(v < -t, -1, 0))
        acc = float((pred == vals).mean())
        if acc > mejor[0]:
            mejor = (acc, float(t))
    out['acierto_3_clases'], out['umbral'] = mejor
    masas, masas_dec = [], []
    for r, l in zip(tabla, lg):
        leg = [int(k) for k in r['jugadas']]
        z = l[leg] - l[leg].max()
        p = np.exp(z) / np.exp(z).sum()
        ok = np.array([r['jugadas'][str(k)] == r['valor'] for k in leg])
        masas.append(float(p[ok].sum()))
        if not ok.all():
            masas_dec.append(float(p[ok].sum()))
    out['masa_optima'] = {'todas': float(np.mean(masas)), 'decisivas': float(np.mean(masas_dec))}
    out['_v'] = v.tolist()
    out['_valor_real'] = vals.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelos', nargs='+', default=['largo1_gen500', 'largo1_final'])
    a = ap.parse_args()
    tabla = json.load(open(TABLA))
    for m in a.modelos:
        r = analizar(m, tabla)
        json.dump(r, open(os.path.join(ROOT, 'resultados', 'analisis', f'red_{m}.json'), 'w'))
        print(m, json.dumps({k: v for k, v in r.items() if not k.startswith('_')}, indent=1))


if __name__ == '__main__':
    main()

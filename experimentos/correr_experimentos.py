"""Corre en la GPU los entrenamientos del estudio: semillas y ablaciones.

Todo es reanudable: si un entrenamiento ya tiene su modelos/<nombre>_final.pt, se salta.
Se ejecutan uno detras de otro (la GPU no se comparte), en el orden de prioridad de abajo.

Grupos:
  semillas   la configuracion de largo1 con otras 4 semillas (90 min c/u, ~6 h).  PRIORIDAD 1
  ablacion   4 variantes x 3 semillas con 30 min c/u (~6 h):                       PRIORIDAD 2
               completo     la misma configuracion que largo1
               sin_sim      sin aumento por simetrias D4 en el self-play
               sin_liga     sin partidas contra versiones anteriores (pool_prob = 0)
               sin_residual bloques convolucionales sin atajo residual

  aperturas  4 corridas (~6 h): aperturas al azar de hasta 8 y 12 jugadas (2 semillas c/u).
  combinado  1 corrida (1,5 h): aperturas hasta 8 y sin liga a la vez.
  pendiente  TODO lo que falta (11 corridas, ~22 h) en orden de prioridad; al final crea para_enviar.zip.
  escala     6 corridas (~15 h): sin liga a 90 min (2 semillas), 3 h, red chica (32x3), red grande (96x8), 6 h.

Uso (desde experimentos/):
    python correr_experimentos.py --grupo semillas
    python correr_experimentos.py --grupo ablacion
    python correr_experimentos.py --grupo pendiente          (lo unico que hay que correr ahora)
    python correr_experimentos.py --grupo todo --listar      (solo muestra lo que falta)
    python correr_experimentos.py --empaquetar               (crea para_enviar.zip con lo ya entrenado)
Al terminar: comprime las carpetas modelos/ y resultados/ y envialas para el analisis con el solver.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
TRAIN = os.path.join(ROOT, 'training', 'train_az_nosearch_v23.py')

BASE = ['--preset', 'full', '--games', '512', '--lr', '1.5e-4', '--target-kl', '0.015',
        '--entropy-end', '0.003', '--max-open', '4']

EXPERIMENTOS = {
    'semillas': [(f'largo1_s{s}', BASE + ['--minutes', '90', '--seed', str(s), '--eval-every', '500'])
                 for s in (2, 3, 4, 5)],
    'ablacion': [(f'abl_{v}_s{s}', BASE + ['--minutes', '30', '--seed', str(s), '--eval-every', '500'] + extra)
                 for s in (1, 2, 3)
                 for v, extra in (('completo', []), ('sin_sim', ['--no-sym-aug']),
                                  ('sin_liga', ['--pool-prob', '0']), ('sin_residual', ['--no-residual']))],
}
# Estudio de escala (~15 h): que pasa con mas tiempo, sin liga, y con redes mas chicas o mas grandes.
_E = lambda nombre, minutos, extra=(), cada=1000: (nombre, BASE + ['--minutes', str(minutos), '--seed', '1',
                                                                 '--eval-every', str(cada)] + list(extra))
EXPERIMENTOS['escala'] = [
    _E('sinliga90_s1', 90, ['--pool-prob', '0']),                       # 1,5 h
    ('sinliga90_s2', BASE + ['--minutes', '90', '--seed', '2', '--eval-every', '1000', '--pool-prob', '0']),
    _E('largo3h_s1', 180),                                              # 3 h
    _E('red_chica_s1', 90, ['--channels', '32', '--blocks', '3']),      # 1,5 h
    _E('red_grande_s1', 90, ['--channels', '96', '--blocks', '8']),     # 1,5 h
    _E('largo6h_s1', 360, cada=2000),                                   # 6 h
]
# Aperturas al azar mas profundas (~6 h): el self-play empieza desde 0..8 o 0..12 jugadas al azar en vez de 0..4,
# para que la red vea mas posiciones de medio juego. Sigue siendo red pura (sin solver ni busqueda).
EXPERIMENTOS['aperturas'] = [
    (f'aper{k}_s{sd}', [x if x != '4' or BASE[i - 1] != '--max-open' else str(k) for i, x in enumerate(BASE)]
     + ['--minutes', '90', '--seed', str(sd), '--eval-every', '1000'])
    for k in (8, 12) for sd in (1, 2)]
# Cruce de las dos ideas anteriores (1,5 h): aperturas hasta 8 y sin liga, para completar el diseno 2x2.
EXPERIMENTOS['combinado'] = [('aper8_sinliga_s1', [x if x != '4' or BASE[i - 1] != '--max-open' else '8' for i, x in enumerate(BASE)]
                              + ['--minutes', '90', '--seed', '1', '--eval-every', '1000', '--pool-prob', '0'])]
# Todo lo que falta, ordenado por prioridad: si se interrumpe, lo ya hecho es lo mas util.
_TODAS = dict(EXPERIMENTOS['aperturas'] + EXPERIMENTOS['combinado'] + EXPERIMENTOS['escala'])
EXPERIMENTOS['pendiente'] = [(n, _TODAS[n]) for n in (
    'aper8_s1', 'sinliga90_s1', 'aper8_sinliga_s1', 'aper12_s1', 'largo3h_s1', 'red_grande_s1', 'red_chica_s1',
    'aper8_s2', 'sinliga90_s2', 'aper12_s2', 'largo6h_s1')]
EXPERIMENTOS['todo'] = EXPERIMENTOS['semillas'] + EXPERIMENTOS['ablacion'] + EXPERIMENTOS['pendiente']


def hecho(nombre):
    return os.path.exists(os.path.join(ROOT, 'modelos', f'{nombre}_final.pt'))


def empaquetar():
    """Crea para_enviar.zip en la raiz con lo unico que hace falta mandar: los modelos finales de las corridas
    nuevas, los checkpoints intermedios de las corridas largas y todos los logs."""
    import glob
    import zipfile
    destino = os.path.join(ROOT, 'para_enviar.zip')
    nuevas = [n for n, _ in EXPERIMENTOS['pendiente'] if hecho(n)]
    archivos = [os.path.join(ROOT, 'modelos', f'{n}_final.pt') for n in nuevas]
    for n in ('largo3h_s1', 'largo6h_s1'):
        archivos += sorted(glob.glob(os.path.join(ROOT, 'modelos', f'{n}_gen*.pt')))
    archivos += sorted(glob.glob(os.path.join(ROOT, 'resultados', 'logs', 'log_*.txt')))
    with zipfile.ZipFile(destino, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in archivos:
            z.write(f, os.path.relpath(f, ROOT))
    print(f'\npara_enviar.zip listo ({os.path.getsize(destino) / 1e6:.0f} MB, {len(nuevas)} corridas nuevas): {destino}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grupo', choices=list(EXPERIMENTOS), default='semillas')
    ap.add_argument('--listar', action='store_true')
    ap.add_argument('--empaquetar', action='store_true', help='solo crea para_enviar.zip con lo ya entrenado')
    a = ap.parse_args()
    if a.empaquetar:
        return empaquetar()
    lista = EXPERIMENTOS[a.grupo]
    falta = [(n, args) for n, args in lista if not hecho(n)]
    print(f'{a.grupo}: {len(lista) - len(falta)}/{len(lista)} hechos; faltan {len(falta)}')
    for n, args in falta:
        print('  ', n, ' '.join(args))
    if a.listar:
        return
    os.makedirs(os.path.join(ROOT, 'resultados', 'logs'), exist_ok=True)
    for n, args in falta:
        log = os.path.join(ROOT, 'resultados', 'logs', f'log_{n}.txt')
        print(f'\n=== {n}  ({time.strftime("%H:%M")})  log: {log}', flush=True)
        with open(log, 'w', encoding='utf-8') as f:
            r = subprocess.run([sys.executable, TRAIN, *args, '--out', n], cwd=os.path.dirname(TRAIN),
                               stdout=f, stderr=subprocess.STDOUT)
        print(f'    termino con codigo {r.returncode}', flush=True)
        if r.returncode != 0:
            print('    Revisa el log; se detiene para no gastar horas con un error.')
            empaquetar()
            sys.exit(r.returncode)
    empaquetar()
    print('Listo. Envia ese archivo para el analisis con el solver.')


if __name__ == '__main__':
    main()

"""Regenera, desde los checkpoints de modelos/, todos los resultados de la evaluacion exacta.

Uso (desde la raiz del repositorio):
    python reproducir.py            # todo (varias horas en CPU; cada paso se salta si ya esta hecho)
    python reproducir.py --rapido   # solo lo que tarda minutos: tablas exactas, precision, tablas y figuras
    python reproducir.py --forzar   # recalcula aunque exista el resultado

No entrena nada: los entrenamientos se lanzan con experimentos/correr_experimentos.py.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(ROOT, 'analisis')
RES = os.path.join(ROOT, 'resultados', 'analisis')
SEMILLAS = ['largo1'] + [f'largo1_s{s}' for s in (2, 3, 4, 5)]
REDES = [f'red:{n}_final{m}' for n in SEMILLAS for m in ('', ':sim')]
BASES = ['aleatorio', 'heuristico', 'alfabeta:2', 'alfabeta:4']


def paso(titulo, salida, script, *args, lento=False):
    """Ejecuta analisis/<script> si su salida no existe (o con --forzar)."""
    if lento and OPC.rapido:
        print(f'[omitido: lento] {titulo}')
        return
    if salida and os.path.exists(os.path.join(RES, salida)) and not OPC.forzar:
        print(f'[ya hecho] {titulo}')
        return
    print(f'[corriendo] {titulo}', flush=True)
    subprocess.check_call([sys.executable, script, *args], cwd=AN)


def main():
    global OPC
    ap = argparse.ArgumentParser()
    ap.add_argument('--rapido', action='store_true')
    ap.add_argument('--forzar', action='store_true')
    OPC = ap.parse_args()
    gen = ['red:largo1_gen500', 'red:largo1_gen500:sim']

    paso('Tabla exacta de aperturas (0-4 fichas)', 'tabla_aperturas.json', 'tabla_aperturas.py')
    paso('Muestra exacta de posiciones profundas (5-20 fichas)', 'tabla_profunda.json',
         'posiciones_profundas.py', '--construir')
    paso('Precision en aperturas', 'aperturas/red_largo1_s5_final_sim.json',
         'evaluar_aperturas.py', '--agentes', *REDES, *gen, *BASES)
    paso('Precision en posiciones profundas', 'profundas/red_largo1_s5_final_sim.json',
         'posiciones_profundas.py', '--agentes', *REDES, *gen, *BASES)
    paso('Cabezas de valor y politica', 'red_largo1_final.json', 'analisis_red.py')
    paso('Aperturas adversarias exhaustivas', 'peor_caso.json', 'peor_caso.py',
         '--modelos', 'largo1_gen500', *[f'{n}_final' for n in SEMILLAS])
    paso('Referencia MCTS', 'mcts_largo1_final.json', 'mcts_referencia.py', lento=True)
    for a in REDES + gen + BASES:
        nombre = a.replace(':sim', '_sim').replace(':', '_')
        paso(f'1000 partidas contra el rival perfecto: {a}', f'partidas/{nombre}__vs__perfecto.json',
             'partidas_exactas.py', '--agente', a, '--rival', 'perfecto', '--partidas', '1000', lento=True)
    print('Listo: los resultados estan en resultados/analisis/.')


if __name__ == '__main__':
    main()

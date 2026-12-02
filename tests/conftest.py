import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for d in ('app', 'analisis', 'training'):
    sys.path.insert(0, os.path.join(ROOT, d))

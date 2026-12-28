"""Runs a project's scene.py with the kit on the import path."""

import os
import runpy
import sys

KIT = os.path.dirname(os.path.abspath(__file__))
folder = os.path.abspath(sys.argv[1])
for p in (KIT, os.path.join(KIT, 'parts'), folder):
    sys.path.insert(0, p)
os.environ['KIT_WORK'] = os.path.join(folder, 'work')
os.makedirs(os.environ['KIT_WORK'], exist_ok=True)
sys.argv = [os.path.join(folder, 'scene.py')]
runpy.run_path(sys.argv[0], run_name='__main__')

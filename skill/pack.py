"""Collects the kit, guides and examples into code-3d-scenes.skill, a skill file for Claude.

  python skill/pack.py [output folder]
"""

import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
out = os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.', 'code-3d-scenes.skill')
files = subprocess.check_output(['git', 'ls-files', 'kit', 'village', 'examples', 'requirements.txt', 'LICENSE', 'skill', 'media/parts.jpg'], text=True).split('\n')
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in filter(None, files):
        if f != 'skill/pack.py':
            z.write(f, 'code-3d-scenes/' + f.removeprefix('skill/'))
print(out, round(os.path.getsize(out) / 1e6, 1), 'MB')

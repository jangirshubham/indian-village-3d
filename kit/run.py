"""One command for everything.

  python kit/run.py build   <project>    model the scene                  (work/scene.blend)
  python kit/run.py picture <project>    render and grade the picture     (out/<name>.png)
  python kit/run.py stages  <project>    render every stage of the build
  python kit/run.py film    <project>    cut-outs, music, build video     (out/<name> - How It Was Made.mp4)
  python kit/run.py all     <project>    all of the above
  python kit/run.py draft   <project>    all of the above, small and rough, to check a scene quickly

  --scale 0.4     smaller pictures (drafts go to work-0.4/)
  --samples 16    fewer light samples per pixel: faster, grainier

Each step runs in its own process, so memory is given back in between.
"""

import argparse
import os
import subprocess
import sys
import time

from project import open_project

KIT = os.path.dirname(os.path.abspath(__file__))


def go(script, *args):
    """run one of the kit's scripts and show its output without Blender's chatter"""
    t, env = time.time(), {**os.environ, 'PYTHONWARNINGS': 'ignore::DeprecationWarning'}
    quiet = ('Fra:', 'Saved:', '| Read blend', 'render  ', 'Info: Saved', 'CUEW')
    p = subprocess.Popen(
        [sys.executable, os.path.join(KIT, script), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    for line in p.stdout:
        if line.strip() and not any(q in line for q in quiet):
            print('  ' + line.rstrip(), flush=True)
    if p.wait():
        sys.exit(f'{script} failed')
    print(f'  ({script} took {time.time() - t:.0f} s)', flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('what', choices=['build', 'picture', 'stages', 'film', 'all', 'draft'])
    a.add_argument('project')
    a.add_argument('--scale', type=float)
    a.add_argument('--samples', type=int)
    a.add_argument('--jobs', type=int, default=os.cpu_count() or 2)
    a = a.parse_args()
    if a.what == 'draft':
        a.scale, a.samples = a.scale or 0.4, a.samples or 8
    proj = os.path.abspath(a.project)
    size = ['--scale', a.scale] if a.scale else []
    some = ['--samples', a.samples] if a.samples else []
    film = bool(open_project(proj).STEPS)
    want = lambda k: a.what == k or (a.what in ('all', 'draft') and (film or k in ('build', 'picture')))
    if want('build'):
        print('building the scene', flush=True)
        go('build.py', proj)
    if want('picture'):
        print('rendering the picture', flush=True)
        go('render.py', proj, *size, *some)
        go('grade.py', proj, *size)
    if want('stages'):
        print('rendering the stages', flush=True)
        go('stages.py', proj, *size, *(['--samples', max(4, a.samples // 2), '--colour-samples', a.samples] if a.samples else []))
    if want('film'):
        print('making the film', flush=True)
        go('prep.py', proj, *size)
        go('music.py', proj, *size)
        go('film.py', proj, 'encode', *size, '--jobs', a.jobs)


if __name__ == '__main__':
    main()

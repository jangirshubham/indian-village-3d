"""Opens a project folder.

A project is a folder with two files:
  scene.py   builds the objects and saves work/scene.blend
  plan.py    says how it is seen: camera, sun, sky, and the steps of the build video
Everything made on the way goes to work/, finished files go to out/.
"""

import importlib.util
import os
import sys

KIT = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = dict(
    NAME='Scene',
    SIZE=(2400, 1800),  # pixels of the finished picture; plan coordinates use these pixels
    CAMERA=dict(pos=(0, -17, 6), look=(0, 10, 2), lens=34),
    SUN=dict(az=-130, el=35, strength=4.6, colour=(1, 0.90, 0.78), sky=0.12, angle=1.1),
    SAMPLES=52,
    LOOK={},
    CLAY={},
    STUDIO={},
    STEPS=[],
    MOVES=[],
    FLOATERS=[],
    PANEL={},
    VIDEO=dict(width=1440, panel=360, fps=30, bpm=100),
    SOUND={},
)


def step(kind, secs, title, text, **more):
    """one step of the build video.

    opening  the finished picture for a moment (hold= seconds), then a quick rewind to bare paper
    land     the ground rolls out (ground=, horizon= are name patterns)
    pop      things spring up one after another (things=[thing(...)], also= pattern that just fades in)
    spread   grass, crops: grows from near to far (objects= pattern)
    colour   clay turns into colour, thing by thing, in a wave from origin= (pixels); hold=, speed=, begin= time it,
             loose= pattern of things painted pixel by pixel instead of whole (ground, grass)
    light    flat studio light becomes the final light (flash=False leaves out the golden sweep, for night scenes)
    sky      sky, mist, smoke, birds and floaters arrive
    end      the finished picture, still alive, settling on the exact image

    Needed: opening, land, at least one pop, colour, light, end. Captions are numbered by themselves.
    """
    return dict(kind=kind, secs=secs, title=title, text=text, **more)


def thing(name, objects, at, secs, depth, **more):
    """something that pops up: objects = name pattern, at = seconds into the step, depth = distance along +y.

    options: ax='left'|'top'|'legs' (where it grows from), grow='y' (only upwards), split=N and spread=S (separate
    pieces, at least N pieces' worth of ripple over S seconds), note= and sound= for the music
    """
    return dict(name=name, objects=objects, at=at, secs=secs, depth=depth, **more)


def timeline(plan):
    """start time of every step, total length, and pop times moved onto the beat"""
    grid = 60 / plan.VIDEO['bpm'] / 4
    start, t = [], 0.0
    for s in plan.STEPS:
        start.append(round(t, 4))
        t += s['secs']
        for q in s.get('things', []):
            q['at'] = round(round(q['at'] / grid) * grid, 3)
    return start, round(t, 4), grid


def build_steps(plan):
    """[(stage number, step index, step)] for the steps that add objects"""
    out, n = [], 0
    for i, s in enumerate(plan.STEPS):
        if s['kind'] in ('land', 'pop', 'spread'):
            n += 1
            out.append((n, i, s))
    return out


def stage_of(plan, name):
    """which build stage an object belongs to; 'colour' = appears with the colour, 'late' = only in the final"""
    import re

    for n, _, s in build_steps(plan):
        if s['kind'] == 'land':
            if re.match(s['ground'], name):
                return 0
            if s.get('horizon') and re.match(s['horizon'], name):
                return n
        pats = [q['objects'] for q in s.get('things', [])] + [s.get('objects'), s.get('also')]
        if any(p and re.match(p, name) for p in pats):
            return n
    for s in plan.STEPS:
        if s['kind'] == 'colour' and s.get('drawn') and re.match(s['drawn'], name):
            return 'colour'
    late = getattr(plan, 'LATE', None)
    if late and re.match(late, name):
        return 'late'
    raise SystemExit(f'plan.py does not say when "{name}" appears: add it to a step, or to LATE')


def open_project(folder, scale=None):
    """load plan.py, fill in defaults and work out sizes; scale < 1 gives a quick draft"""
    folder = os.path.abspath(folder)
    for p in (KIT, os.path.join(KIT, 'parts'), folder):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location('plan', os.path.join(folder, 'plan.py'))
    plan = importlib.util.module_from_spec(spec)
    sys.modules['plan'] = plan
    spec.loader.exec_module(plan)
    for k, v in DEFAULTS.items():
        have = getattr(plan, k, None)
        setattr(plan, k, {**v, **(have or {})} if isinstance(v, dict) else v if have is None else have)
    scale = float(scale or os.environ.get('KIT_SCALE') or 1)
    plan.SCALE = scale
    plan.W, plan.H = (int(round(q * scale / 4)) * 4 for q in plan.SIZE)
    plan.U = plan.W / plan.SIZE[0]  # full-size pixels -> pixels of this run
    plan.PX = plan.W / 2400  # blur radii and margins were tuned on a 2400 px wide picture
    plan.DIR = folder
    plan.WORK = os.path.join(folder, 'work' if scale == 1 else f'work-{scale:g}')
    plan.OUT = os.path.join(folder, 'out')
    os.makedirs(plan.WORK, exist_ok=True)
    os.makedirs(plan.OUT, exist_ok=True)
    return plan


def work(plan, *parts):
    p = os.path.join(plan.WORK, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def blend_file(plan):
    """the model does not depend on the picture size, so drafts share it"""
    return os.path.join(plan.DIR, 'work', 'scene.blend')


def final_render(plan):
    """the finished render; render.py --patch writes a corrected copy (final.npy), and the newer of the two counts"""
    both = [p for p in (work(plan, 'final.npy'), work(plan, 'final.exr')) if os.path.exists(p)]
    return max(both, key=os.path.getmtime) if both else work(plan, 'final.exr')

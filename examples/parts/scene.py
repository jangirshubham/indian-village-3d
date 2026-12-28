"""One picture of every ready-made part, with its name in front of it.

python kit/run.py picture examples/parts      (after: python kit/run.py build examples/parts)
"""

import math
import os

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
from toolkit import *
from materials import *
from homes import *
from trees import *
from figures import *
from props import *

ink = material('ink', lambda s: s.bsdf(srgb('#4A3527'), 0.9))
floor = np.array([[-200, -60, 0], [200, -60, 0], [200, 300, 0], [-200, 300, 0]], float)
mesh_np('ground', floor, np.array([[0, 1, 2, 3]]), material('floor', lambda s: s.bsdf(srgb('#EBD5B2'), 0.95)))


def show(label, obs, x, y, rz=0.0, s=1.0, front=1.0, size=0.34, z=0.0):
    """put a part at x, y and write its name front metres nearer to the camera"""
    place(obs, (x, y, z), rz, s)
    place(text('label', label, size * 1.35, ink, 0.002), (x, y - front, size * 0.4), r=(-0.62, 0, 0))  # leaning back towards the camera


one = lambda mb, name='pot': [mb.obj(name, m_vcol('potv', 0.6, 0.35, 0.14, 0.15, 20))]
# small things
for i, (k, c) in enumerate((('matka', '#B5613A'), ('kalash', '#D8A23A'), ('bowl', '#B5613A'), ('bucket', '#8FA3A8'))):
    show(f"pot '{k}'", one(pot(k, c)), -9.6 + 1.75 * i, 0, 0, 1.5, 0.75, 0.26)
show('hen', hen('hen1'), -2.5, 0, 0.6, 1.4, 0.75, 0.26)
show('hen rooster', hen('hen2', '#B5561E', '#15302A', rooster=True), -0.7, 0, 0.6, 1.4, 0.75, 0.26)
show('hoop', hoop(), 1.0, 0, 0.9, 1.4, 0.75, 0.26)
show('kite', kite('kite1', '#E3262E', '#F6C21C'), 2.5, 0.2, 0, 0.9, 0.95, 0.26, 0.8)
show('tuft', [tuft('tuft1', 40, 0.3, 0.12)], 3.9, 0, 0, 1.5, 0.75, 0.26)
show('flower', [flower('flower1', '#F7F2E8', 7)], 5.3, 0, 0, 1.9, 0.75, 0.26)
show('mustard', [mustard('mustard1')], 6.8, 0, 0, 0.8, 0.75, 0.26)
show('bush', [bush('bush1', flowers=80)], 8.6, 0, 0, 0.9, 0.95, 0.26)
# people
for i, (label, who) in enumerate(
    (
        ("woman 'pot'", woman('p1', '#C2185B', '#F2B81F', '#2E7D6B', 'pot', SK1, 0, 2)),
        ("woman 'hip'", woman('p2', '#7A2E8E', '#F1C232', '#E0752D', 'hip', SK2, 3)),
        ("woman 'well'", woman('p3', '#1F8FA0', '#F0C34A', '#C2412D', 'well', SK3, 2)),
        ("man 'stand'", man('p4', 'stand', turb='#D81B60', waist='#2F6B4F')),
        ("man 'cross'", man('p5', 'cross', turb='#F0B429', skin=SK3)),
        ("kid 'run'", kid('p6', '#F2C230', '#274B7A', 'run')),
        ("kid 'kite'", kid('p7', '#E8541E', '#3B4A5C', 'kite')),
    )
):
    show(label, who, -9.6 + 2.1 * i, 3.6, 0.25, 1, 0.9, 0.28)
show("charpai + man 'sit'", charpai(), 6.3, 4.0, 0.15, 1, 1.35, 0.28)
place(man('p8', 'sit', turb='#E2501E'), (6.4, 3.65, 0), 0.15)
show('tulsi', tulsi(), 9.4, 4.0, 0.3, 1, 1.3, 0.28)
# animals and yard
show('cow', cow('cow1'), -10.6, 8.6, 0.5, 1, 1.5)
show('cow (calf)', cow('cow2', '#D9B58E', '#8B5E3C', seed=9), -7.4, 8.6, 0.5, 0.6, 1.5)
show('goat', goat('goat1'), -4.9, 8.6, 0.6, 1, 1.5)
show('peacock', peacock(), -2.2, 8.4, 2.6, 1, 1.3)
show('handpump', handpump(), 1.9, 8.8, 2.4, 1, 1.7)
show('bicycle', bicycle(), 4.6, 8.6, 0.2, 1, 1.5)
show('fence', fence([(6.6, 8.6, 0), (9.6, 8.6, 0)]), 0, 0, 0, 1, -100)
place(text('label', 'fence', 0.46, ink, 0.002), (8.1, 7.1, 0.14), r=(-0.62, 0, 0))
show('banana', banana(), 12.4, 9.2, 0.4, 1, 2.0)
# bigger things
show('well', well(), -11.0, 15.4, -0.2, 1, 3.0, 0.45)
show('cart', cart(), -4.2, 15.4, 2.8, 1, 3.0, 0.45)
show('haystack', haystack(), 2.4, 15.4, 0, 1, 3.0, 0.45)
show('bougainvillea (bush)', [bush('bush2', (1.0, 0.8, 1.15), 3600, (0.075, 0.05), flowers=560, seed=3)], 8.4, 15.6, 0.3, 1.15, 3.0, 0.45)
show('garland', garland('garland1', (-1.3, 0, 1.9), (1.3, 0, 1.9), 0.35, 34, drops=5), 17.6, 15.4, 0, 1, 2.8, 0.45)
# houses and trees
show('mud_hut', mud_hut(), -18.2, 26.5, 0.15, 1, 6.2, 0.7)
show('tiled_house', tiled_house(), -6.2, 27.0, 0.05, 1, 6.7, 0.7)
show('painted_house', painted_house(), 6.2, 26.5, -0.05, 1, 6.2, 0.7)
show('temple', temple(), 18.0, 27.0, -0.2, 1, 6.7, 0.7)
show('chabutra + banyan', chabutra(), -19.0, 48.0, 0, 1, 4.6, 0.9)
place(banyan(), (-19.0, 48.0, 0.45))
show('neem', neem(), -6.0, 48.0, 0, 1, 4.6, 0.9)
show('neem, other colours', neem('neem2', 12, 7.0, cols=('#C8792A', '#E6A93C', '#9C4A22')), 4.0, 48.0, 0, 1, 4.6, 0.9)
show('palm', palm('palm1', 7.5), 12.0, 48.0, 0, 1, 4.6, 0.9)
show("palm 'date'", palm('palm2', 7.0, 9, 0.6, 'date'), 18.6, 48.0, 0, 1, 4.6, 0.9)
show('pole', pole(), 32.0, 48.0, 0.1, 1, 4.6, 0.9)
bpy.ops.wm.save_as_mainfile(filepath=os.environ['KIT_WORK'] + '/scene.blend')

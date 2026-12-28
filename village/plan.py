"""How the village is seen: camera, dawn light, painted sky, and the steps of the build video.

Pixel values (camera moves, boxes) are for the full-size picture, 2400 x 1800.
"""

import json
import math
import os

import numpy as np

NAME = 'Indian Village'
SIZE = (2400, 1800)
SAMPLES = 52
CAMERA = dict(pos=(0.5, -17.2, 6.1), look=(0.35, 10, 2.1), lens=34)
SUN = dict(az=-127, el=18, strength=5.4, colour=(1, 0.70, 0.40), sky=0.108, angle=1.1)

LOOK = dict(  # dawn
    exposure=1.35,
    vignette=0.10,
    sky=[
        (-6, '#FBE6C8'),
        (0, '#FBE4C4'),
        (2.5, '#F9DEC2'),
        (5, '#EDDACB'),
        (7.2, '#D3D7DC'),
        (9.5, '#B0CDE3'),
        (12, '#8FBDE0'),
        (16, '#6FA6D6'),
        (24, '#5594CF'),
    ],
    glow=dict(az=-30, width=26, height=7.5, colour='#FCDCA8', amount=0.50),
    cloud_colours=('#CDB9CB', '#F3D9D2', '#FFF1DF'),
    wisps=dict(amount=0.34, colour='#FFF3E6'),
    mist=dict(density=0.0030, near=8, sun_side=(0.86, 0.755, 0.665), far_side=(0.66, 0.67, 0.76), az=-30, width=34),
    # clouds: (degrees right of centre, degrees above the horizon, width, height)
    clouds=[
        (-20, 9.4, 11, 2.9),
        (-7.5, 11.6, 8.5, 2.0),
        (-16.5, 5.6, 9.0, 1.5),
        (1.5, 7.9, 8.5, 2.1),
        (-1.0, 14.2, 9.5, 1.7),
        (11, 12.2, 7.0, 1.7),
        (25.0, 10.2, 8.0, 2.4),
        (8.8, 4.9, 6.5, 1.0),
        (24.5, 5.4, 7.0, 1.3),
        (-27, 4.2, 6.0, 1.2),
        (-4.0, 4.6, 5.0, 0.8),
    ],
    smoke=[dict(x=0.2170, y=0.362, height=0.30, amount=0.62)],  # kitchen smoke through the first thatched roof
    # birds: (x, y, size, wing lift, tilt), x and y from 0 to 1
    birds=[
        (0.415, 0.115, 1.0, 0.5, -0.1),
        (0.437, 0.098, 0.85, 0.9, 0.05),
        (0.452, 0.122, 0.9, 0.2, -0.05),
        (0.470, 0.104, 0.75, 0.7, 0.1),
        (0.482, 0.130, 0.7, 0.4, 0),
        (0.395, 0.140, 0.8, 0.8, 0.1),
        (0.268, 0.178, 0.55, 0.4, 0),
        (0.281, 0.170, 0.5, 0.8, 0.1),
    ],
)

# --------------------------------------------------------------------
# the build video
# --------------------------------------------------------------------
from project import step, thing  # noqa: E402

VIDEO = dict(width=1440, panel=360, fps=30, bpm=100)
CLAY = dict(dark_things=r'^(A_dark|B_dark|C_dark|well_in|C_solar|C_tank)')  # openings stay dark in the clay stages
LATE = r'^kite'  # only in the finished picture


STEPS = [
    step('opening', 2.4, 'Indian Village', 'Built step by step, entirely in code', hold=1.2),
    step('land', 3.6, 'The land', 'Bare ground, a cart track and far hills', ground=r'^ground$', horizon=r'^hills'),
    step(
        'pop',
        4.8,
        'The homes',
        'Thatch, tile and brick, and a temple',
        things=[
            # name, objects, seconds into the step, seconds to land, distance
            thing('mud hut', r'^A_[a-z_]+$', 0.30, 0.85, 4.4, note=0),
            thing('blue house', r'^C_[a-z]+$', 0.95, 0.75, 18.6, ax='left', note=3),
            thing('tiled house', r'^B_[a-z]+$', 1.45, 0.75, 21.5, note=5),
            thing('right hut', r'^A_.*\.001$', 1.90, 0.70, 17, note=7),
            thing('house behind', r'^B_.*\.001$', 2.15, 0.60, 27, note=6),
            thing('far hut', r'^A_.*\.002$', 2.25, 0.50, 31, sound='none'),
            thing('far house', r'^C_.*\.001$', 2.30, 0.50, 33.5, sound='none'),
            thing('temple', r'^temple', 2.55, 0.80, 86, sound='temple bell'),
        ],
    ),
    step(
        'pop',
        4.8,
        'The trees',
        'A banyan with 39,300 leaves, neem and palms',
        things=[
            thing('platform', r'^chabutra', 0.20, 0.50, 9.6, note=0),
            thing('banyan', r'^banyan', 0.40, 1.25, 9.7, note=3),
            thing('neem', r'^neem1_(br|lv)$', 1.35, 0.85, 12.5, note=5),
            thing('neem right', r'^neem1_.*\.001$', 1.65, 0.70, 25, note=6),
            thing('neem left', r'^neem1_.*\.002$', 1.75, 0.70, 34, note=7),
            thing('neem middle', r'^neem1_.*\.003$', 1.85, 0.60, 27.5, note=8),
            thing('banana', r'^ban1_[tl]$', 2.05, 0.60, 8.6, note=5),
            thing('banana left', r'^ban1_[tl]\.001$', 2.10, 0.50, 1.9, sound='none'),
            thing('banana right', r'^ban1_[tl]\.002$', 2.15, 0.50, 24, sound='none'),
            thing('banana behind', r'^ban1_[tl]\.003$', 2.15, 0.50, 14.7, sound='none'),
            thing('banana far', r'^ban1_[tl]\.004$', 2.20, 0.50, 25, sound='none'),
            thing('bougainvillea', r'^bougain$', 2.20, 0.50, 16, sound='none'),
            thing('bougainvillea left', r'^bougain\.001$', 2.20, 0.50, 17.2, sound='none'),
            thing('palms', r'^palms', 2.25, 0.80, 47, split=True, spread=0.75, sound='ripple'),
            thing('far trees', r'^fartrees', 2.55, 1.00, 60, grow='y', sound='none'),
            thing('shrubs', r'^shrubs', 2.70, 0.50, 24, split=True, spread=0.60, sound='patter'),
        ],
    ),
    step(
        'pop',
        4.8,
        'Everyday things',
        'Well, bullock cart, cot, pots and hand pump',
        also=r'^litter',
        things=[
            thing('well', r'^well_', 0.25, 0.80, 3.4, note=0),
            thing('well pots', r'^wellpot', 0.75, 0.45, 1.4, split=True, spread=0.35, sound='clay'),
            thing('cart', r'^cart', 1.00, 0.75, -1.7, note=3, sound='wood'),
            thing('cot', r'^charpai', 1.45, 0.60, -1.75, note=5, sound='wood'),
            thing('tulsi', r'^tulsi', 1.70, 0.55, -2.5, note=7, sound='wood'),
            thing('yard pots', r'^yardpot', 1.95, 0.45, 1.9, split=True, spread=0.45, sound='clay'),
            thing('hand pump', r'^pump', 2.35, 0.50, 14, note=8, sound='wood'),
            thing('washing', r'^(washing|line|linepost)$', 2.60, 0.60, 15.2, ax='top', sound='whoosh'),
            thing('bicycle', r'^bicycle', 2.85, 0.50, 17.6, note=9, sound='bicycle bell'),
            thing('fence', r'^fence$', 3.00, 0.50, 8.3, note=6, sound='wood'),
            thing('haystack', r'^stack1', 3.05, 0.55, 12, note=5, sound='wood'),
            thing('haystack left', r'^stack2', 3.10, 0.50, 5.6, sound='none'),
            thing('fence far', r'^fence\.001$', 3.15, 0.45, 20, sound='none'),
            thing('poles', r'^(pole|wire)', 3.25, 0.70, 26, grow='y', note=3, sound='wood'),
        ],
    ),
    step(
        'pop',
        6.0,
        'People and animals',
        '13 villagers, cows, goats, hens, a peacock',
        things=[
            thing('woman with two pots', r'^w1', 0.55, 0.60, -1.55, note=5, sound='mallet'),
            thing('woman with a pot', r'^w2', 0.85, 0.60, -0.55, note=6, sound='mallet'),
            thing('woman by the well', r'^w4', 1.15, 0.60, 2.75, note=7, sound='mallet'),
            thing('woman drawing water', r'^(w3|rope2)', 1.45, 0.60, 5.0, note=8, sound='mallet'),
            thing('man on the cot', r'^m1', 1.75, 0.55, -2.1, note=5, sound='mallet'),
            thing('elder 1', r'^m2', 2.05, 0.50, 8.5, note=8, sound='mallet'),
            thing('elder 2', r'^m3', 2.20, 0.50, 7.7, note=9, sound='mallet'),
            thing('elder 3', r'^m4', 2.35, 0.50, 7.3, note=10, sound='mallet'),
            thing('child 1', r'^k1', 2.65, 0.45, 6.6, note=8, sound='mallet'),
            thing('hoop', r'^hoop', 2.72, 0.45, 6.0, sound='none'),
            thing('child 2', r'^k2', 2.80, 0.45, 7.7, note=9, sound='mallet'),
            thing('child 3', r'^k3', 2.95, 0.45, 8.6, note=10, sound='mallet'),
            thing('goat 1', r'^g3', 3.18, 0.40, 13.2, note=10, sound='light mallet'),
            thing('goat 2', r'^g1', 3.28, 0.40, 14.4, note=11, sound='light mallet'),
            thing('goat 3', r'^g2', 3.38, 0.40, 13.9, note=12, sound='light mallet'),
            thing('goatherd', r'^m5', 3.50, 0.50, 15.1, note=7, sound='mallet'),
            thing('white cow', r'^c1', 3.72, 0.55, 9.5, note=0, sound='cowbell'),
            thing('calf', r'^calf', 3.90, 0.45, 11.2, note=5, sound='mallet'),
            thing('brown cow', r'^c2', 4.05, 0.50, 9.8, note=3, sound='cowbell'),
            thing('child with a kite', r'^k4', 4.20, 0.40, 17, note=12, sound='mallet'),
            thing('hen 1', r'^h1', 4.32, 0.35, -4.35, note=13, sound='light mallet'),
            thing('hen 2', r'^h2', 4.42, 0.35, -4.75, note=14, sound='light mallet'),
            thing('rooster', r'^h3', 4.52, 0.35, -4.75, note=15, sound='light mallet'),
            thing('hen 3', r'^h4', 4.62, 0.35, -4.25, note=12, sound='light mallet'),
            thing('hen 4', r'^h5', 4.72, 0.35, -3.75, note=13, sound='light mallet'),
            thing('peacock', r'^pea', 4.95, 0.60, -4.5, ax='legs', sound='chord'),
        ],
    ),
    step(
        'spread',
        3.6,
        'Grass and fields',
        'Grass, wildflowers, wheat and mustard',
        objects=r'^(grass|shortgrass|wildflowers|stones|marigolds|mustard|wheat)',
    ),
    step(
        'colour',
        7.2,
        'The colour',
        'Walls, saris, leaves and earth get their paint',
        origin=(440, 1080),
        hold=480,
        speed=880,
        begin=2.75,
        loose=r'^(ground|hills|grass|shortgrass|stones|wildflowers|mustard|wheat|fartrees|litter|rangoli)',
        first={  # the front hut is painted before the wave starts
            r'^A_walls$': 0.55,
            r'^A_plinth$': 0.85,
            r'^A_(door|dark)$': 1.05,
            r'^A_(rafters|roof_core|roof_straw)$': 0.95,
            r'^A_roof_poles$': 1.05,
            r'^A_toran_[fl]$': 1.30,
            r'^yardpot': 1.20,
            r'^marigolds': 2.05,
            r'^tulsi_b$': 2.35,
            r'^tulsi_p$': 2.45,
            r'^charpai_f$': 2.55,
            r'^charpai_w$': 2.65,
            r'^m1$': 2.75,
        },
        before=(0.0, 0.38, 0.20, 0.50),  # part of the picture (x0, x1, y0, y1; y from the bottom) with drawings on it
        painted_materials=['art'],
        drawn=r'^rangoli',
    ),
    step('light', 3.6, 'The sunlight', 'A low, golden morning sun from the left'),
    step('sky', 6.0, 'The sky', 'Clouds, mist, kites, birds and kitchen smoke'),
    step('end', 6.0, 'Indian Village', 'From bare land to finished picture'),
]

# camera: (step, seconds after it starts, centre x, centre y, width of the view); step -1 = end of the film
MOVES = [
    (0, 0.0, 1200, 900, 2400),
    (2, -0.2, 1200, 900, 2400),
    (2, 1.6, 1130, 860, 2230),
    (3, -0.2, 1130, 850, 2160),
    (3, 1.3, 1400, 760, 2000),
    (4, -0.4, 1380, 770, 1960),
    (4, 0.7, 1570, 1140, 1660),
    (4, 1.35, 1570, 1140, 1660),
    (4, 2.3, 830, 1160, 1660),
    (4, 2.8, 850, 1140, 1680),
    (4, 4.1, 1200, 900, 2400),
    (5, -0.1, 1200, 900, 2400),
    (5, 1.0, 1240, 1110, 1800),
    (5, 2.4, 1300, 1105, 1850),
    (5, 3.9, 1330, 1070, 1940),
    (5, 5.0, 1330, 1100, 1860),
    (6, -0.3, 1310, 1090, 1880),
    (6, 1.5, 1200, 900, 2400),
    (7, -0.1, 1200, 900, 2400),
    (7, 1.0, 640, 1085, 1230),
    (7, 2.9, 630, 1100, 1190),
    (7, 5.4, 1200, 900, 2400),
    (9, -0.2, 1200, 900, 2400),
    (9, 1.2, 1130, 700, 1866),
    (9, 3.3, 1110, 700, 1866),
    (9, 5.6, 1200, 900, 2400),
    (-1, 0.0, 1200, 900, 2400),
]

# kites: cut from the finished picture (box), they climb from rise_from and sway
FLOATERS = [
    dict(box=(473, 142, 514, 193), at=2.05, rise_from=(300, 640), wobble=1.0),
    dict(box=(813, 236, 860, 297), at=2.35, rise_from=(960, 640), wobble=1.3),
    dict(box=(1182, 177, 1220, 230), at=2.65, rise_from=(1290, 560), wobble=0.8),
]

PANEL = dict(back=(124, 46, 27), text=(250, 241, 226), accent=(247, 173, 38), soft=(240, 217, 190), border='triangles', pieces=36)


def drawing_times(plan):
    """when each pixel of the wall painting and the rangoli is drawn: seconds, following the hand"""
    W, H, u = plan.W, plan.H, plan.U
    M = np.linalg.inv(np.array(json.load(open(os.path.join(plan.WORK, 'objects.json')))['A_walls']))
    pos, look = np.array(CAMERA['pos'], float), np.array(CAMERA['look'], float)
    f = (look - pos) / np.linalg.norm(look - pos)
    r = np.cross(f, (0, 0, 1))
    r /= np.linalg.norm(r)
    up, k = np.cross(r, f), 36 / CAMERA['lens'] / 2
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    y0, y1, x1 = int(900 * u), int(1440 * u), int(900 * u)
    px, py = (X[y0:y1, :x1] + 0.5) / W * 2 - 1, (1 - (Y[y0:y1, :x1] + 0.5) / H * 2) * H / W
    ray = f + r * (px[..., None] * k) + up * (py[..., None] * k)
    o, d = M[:3, :3] @ pos + M[:3, 3], ray @ M[:3, :3].T
    s = (-2.1 - o[1]) / d[..., 1]  # where the ray meets the front wall
    x, z = o[0] + d[..., 0] * s, o[2] + d[..., 2] * s
    turn = lambda a, b: (np.arctan2(a, b) + math.pi) / (2 * math.pi)
    A = 0.95 * (x + 3) / 6 + 0.25  # borders run from left to right
    ring = np.hypot(x + 2.05, z - 1.42) < 0.78
    A = np.where(ring & (z > 0.78), 0.45 + 1.05 * turn(z - 1.42, x + 2.05), A)  # the dancers, round the ring
    door = (np.abs(x + 0.35) < 0.92) & (z < 2.25)
    path = np.where(x < -0.95, z / 2.2 * 0.4, np.where(x > 0.25, 1 - z / 2.2 * 0.4, 0.4 + (x + 0.95) / 1.2 * 0.2))
    A = np.where(door & (np.abs(x + 0.35) > 0.5), 0.55 + 0.95 * path, A)  # up, across and down the door
    plant = (np.abs(x - 0.78) < 0.30) & (z > 0.78)
    A = np.where(plant, 0.95 + 0.75 * (z - 0.78) / 1.2, A)  # the plant grows upwards
    window = (np.abs(x - 1.62) < 0.66) & (np.abs(z - 1.18) < 0.68) & (z > 0.72)
    A = np.where(window & ~plant, 1.05 + 0.80 * turn(z - 1.18, x - 1.62), A)
    A = np.where((x > 2.28) & (z > 0.78), 1.45 + 0.45 * (2.1 - z) / 1.3, A)  # sun and birds last
    T = np.full((H, W), 1.0, np.float32)
    T[y0:y1, :x1] = 0.95 + A
    a, b = (X - 352 * u) / (95 * u), (Y - 1366 * u) / (42 * u)
    spot = (np.abs(a) < 130 / 95) & (np.abs(b) < 75 / 42) & (Y > 1290 * u)
    return np.where(spot, 2.10 + 0.55 * np.clip(np.hypot(a, b), 0, 1.2) + 0.30 * turn(b, a), T).astype(np.float32)

"""An Indian village at dawn: models everything and saves work/scene.blend.

  python kit/run.py build village

Object names matter: plan.py uses them to decide what appears when in the build video.
"""

import os
import time

import bpy

T0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
from toolkit import *
from materials import *
from homes import *
from trees import *
from figures import *
from props import *
from scipy.interpolate import PchipInterpolator

import wall_art

WORK = os.environ['KIT_WORK']

S = bpy.context.scene


def log(*a):
    print('[%.0fs]' % (time.time() - T0), *a, flush=True)


g = np.random.default_rng(21)

# ------------------------------------------------------------------ terrain
LY = np.array([-16, -10, -5, 0, 5, 10, 16, 22, 30, 40, 52, 66, 90, 140.0])
LX = np.array([3.6, 2.8, 1.5, 0.5, 0.15, 0.55, 1.7, 2.8, 3.2, 2.6, 2.4, 4.6, 6.2, 6.2])
_lx = PchipInterpolator(LY, LX, extrapolate=True)


def lane_x(y):
    return _lx(np.clip(y, -16, 140)).astype(np.float32)


def lane_d(x, y):
    return x - lane_x(y)


A_ = (-6.7, 4.4, 0.20)
B_ = (8.0, 21.5, -0.10)
C_ = (-3.3, 18.6, 0.06)
T_ = (9.3, 9.6)
W_ = (4.1, 3.4)


def loc(h, x, y, z=0.0):
    c, s = math.cos(h[2]), math.sin(h[2])
    return (h[0] + x * c - y * s, h[1] + x * s + y * c, z)


def lane_mask(x, y):
    n = (fbm(np.stack([x * 0.8, y * 0.8], -1), 3, 3) - 0.5) * 1.5
    return smoothstep(2.25, 1.15, np.abs(lane_d(x, y)) + n * 0.55)


def blob(x, y, cx, cy, rx, ry, soft=0.35):
    n = (fbm(np.stack([x * 0.6, y * 0.6], -1), 3, 9) - 0.5) * 0.7
    return smoothstep(1 + soft, 1 - soft, np.hypot((x - cx) / rx, (y - cy) / ry) + n)


def bare(x, y):
    m = lane_mask(x, y)
    for a in (
        (-5.4, -0.2, 5.2, 3.4),
        (-6.7, 4.4, 5.0, 4.2),
        (*W_, 3.4, 3.0),
        (*T_, 4.6, 4.2),
        (C_[0], C_[1] - 3.8, 4.6, 2.6),
        (C_[0], C_[1], 4.2, 3.6),
        (B_[0] - 0.4, B_[1] - 5.0, 5.2, 2.4),
        (B_[0], B_[1], 4.5, 3.8),
        (6.6, -2.0, 2.8, 1.8),
    ):
        m = np.maximum(m, blob(x, y, *a))
    return m


FIELDS = [
    ('m', -46, 0.2, 33, 45),
    ('w', -60, 0.4, 47, 58),
    ('m', -70, 1.5, 60, 74),
    ('w', 6.0, 50, 32, 42),
    ('m', 5.6, 60, 44, 57),
    ('w', 9, 70, 59, 72),
    ('m', 12, 80, 75, 92),
    ('w', -80, 0, 76, 95),
]


def height(x, y):
    p = np.stack([x, y], -1)
    h = (fbm(p * 0.16, 3, 1) - 0.5) * 0.55 * smoothstep(0, 1, 1) + (fbm(p * 0.9, 3, 5) - 0.5) * 0.10
    L = lane_mask(x, y)
    d = np.abs(lane_d(x, y))
    h = h * (1 - 0.45 * L) - 0.05 * L - 0.045 * L * np.exp(-(((d - 0.72) / 0.17) ** 2)) + 0.018 * L * (fbm(p * 5, 2, 8) - 0.5)
    return h + 0.012 * (fbm(p * 7, 2, 31) - 0.5)


def gz(x, y):
    return float(height(np.array([x], np.float32), np.array([y], np.float32))[0])


def ground_mask(x, y):
    """lane, bare earth, field"""
    fields = np.zeros_like(x)
    for ty, x0, x1, y0, y1 in FIELDS:
        fields[(x > x0) & (x < x1) & (y > y0) & (y < y1)] = 1
    return np.stack([lane_mask(x, y), bare(x, y), fields], 1)


def ground_mat():
    def b(s):
        p = s.pos()
        a = s.attr('mask')
        m = s.sep(s.attr('mask', 'Vector'))
        lane, bar, fld = m[0], m[1], m[2]
        n1_ = s.noise(p, 0.55, 5, 0.6)
        n2 = s.noise(p, 3.2, 6, 0.65)
        n3 = s.noise(p, 26, 4, 0.65)
        v = s.voro(p, 38)
        dirt = s.mix(s.ramp(n1_, [(0.32, 0.0), (0.68, 1.0)]), srgb('#A67B52'), srgb('#C49A6C'))
        dirt = s.mix(s.ramp(n2, [(0.42, 0.0), (0.72, 0.55)]), dirt, srgb('#8E6844'))
        road = s.mix(s.ramp(n2, [(0.35, 0.0), (0.7, 1.0)]), srgb('#C9A077'), srgb('#D9B88E'))
        dirt = s.mix(s.math('MULTIPLY', lane, 0.75), dirt, road)
        grass = s.mix(s.ramp(n2, [(0.35, 0.0), (0.65, 1.0)]), srgb('#7D8238'), srgb('#A39D50'))
        grass = s.mix(s.ramp(n1_, [(0.42, 0.0), (0.66, 0.8)]), grass, srgb('#B59F64'))
        e = s.ramp(s.math('ADD', bar, s.math('MULTIPLY', s.math('SUBTRACT', n3, 0.5), 0.55)), [(0.35, 0.0), (0.62, 1.0)])
        col = s.mix(e, grass, dirt)
        col = s.mix(fld, col, srgb('#6F6A36'))
        peb = s.ramp(v, [(0.05, 1.0), (0.16, 0.0)])
        col = s.mix(s.math('MULTIPLY', peb, 0.35), col, srgb('#D9C4A4'))
        h = s.math('ADD', s.math('MULTIPLY', n3, 0.5), s.math('ADD', s.math('MULTIPLY', n2, 0.9), s.math('MULTIPLY', peb, 0.25)))
        return s.bsdf(col, 0.96, s.bump(h, 0.55, 0.05), 0.1)

    return material('ground', b)


terrain('ground', height, ground_mat(), ground_mask)
log('ground')


# ------------------------------------------------------------------ helpers
def put(obs, x, y, rz=0.0, s=1.0, z=None, dz=0.0):
    """stand something on the ground at x, y"""
    return place(obs, (x, y, (gz(x, y) if z is None else z) + dz), rz, s)


# ------------------------------------------------------------------ buildings
wall_art.wall(f'{WORK}/wall_art.png')
wall_art.rangoli(f'{WORK}/rangoli.png')
a = mud_hut(f'{WORK}/wall_art.png')
a2 = clone(a)
a3 = clone(a)
put(a, *A_, z=gz(-5, 1) - 0.02)
log('A')
b = tiled_house()
b0 = clone(b)
put(b, *B_, z=gz(B_[0], B_[1] - 3))
c = painted_house()
put(c, *C_, z=gz(C_[0], C_[1] - 3))
log('B C')
hz = gz(C_[0], C_[1] - 3)
put(a2, 17.5, 17.0, -0.5, 0.85)
put(a3, -3.6, 37.0 - 6.2, 0.35, 0.82)
c2 = painted_house('#E3A08C')
put(c2, 10.5, 33.5, -0.25, 0.92)
put(b0, -11.2, 27.0, 0.30, 0.95)
log('C2')

# ------------------------------------------------------------------ the big tree
t = banyan()
put(t, *T_, dz=0.45)
put(chabutra(), *T_)
log('banyan')
n1o = neem('neem1', 7, 8.6)
n1c = [clone(n1o) for _ in range(3)]
put(n1o, -12.0, 12.5)
put(n1c[0], 16.5, 25.0, 1.7, 0.95)
put(n1c[1], -16.5, 34.0, 2.8, 1.0)
put(n1c[2], 1.2 - 6.8, 27.5, 0.8, 0.74)
log('neem')

# ------------------------------------------------------------------ well, cart, yard
wr = -0.20
put(well(), *W_, rz=wr)
W3 = (*W_, wr)
ct = cart()
put(ct, 7.3, -1.7, math.pi + 0.42)
put(haystack('stack1', 1.45, 2.9), 15.0, 12.0)
put(haystack('stack2', 1.25, 2.5, 5), -10.9, 5.6)
CH = (-2.55, -1.75, 0.42)
put(charpai(), *CH)
put(tulsi(), -6.7, -2.55, 0.30, 0.95)
put(peacock(), 3.35, -4.1, 2.55, 1.12)
put(handpump(), -0.55, 14.1, 2.4)
bk = bicycle()
bz = loc(B_, -3.2, -4.35)
put([bk[0]], bz[0], bz[1], B_[2] + 0.05, 1.0)
bk[0].matrix_world = bk[0].matrix_world @ Matrix.Rotation(-0.16, 4, 'X')
P_ = [
    ('matka', '#B5613A', 1.05, 1.25, -2.6),
    ('matka', '#A2512F', 0.9, 1.78, -2.5),
    ('matka', '#3B2F2A', 0.8, 1.5, -2.95),
    ('kalash', '#D8A23A', 0.9, 2.2, -2.75),
    ('bowl', '#B5613A', 0.9, 2.45, -3.2),
    ('bucket', '#8FA3A8', 1.0, 0.85, -3.15),
]
for k, co, s_, x, y in P_:
    m = pot(k, co, s_)
    o = m.obj('yardpot', m_vcol('potv', 0.6, 0.35, 0.14, 0.15, 20))
    p = loc(A_, x, y)
    put([o], p[0], p[1], 0, 1, gz(-5, 1) + 0.42)
for x, y, k, co, s_ in (
    (2.35, 1.35, 'matka', '#B5613A', 1.0),
    (2.85, 1.0, 'matka', '#A9552F', 0.88),
    (5.9, 2.2, 'bucket', '#8FA3A8', 1.05),
    (1.95, 1.85, 'kalash', '#D8A23A', 0.95),
):
    put([pot(k, co, s_).obj('wellpot', m_vcol('potv'))], x, y, 0, 1, dz=0.08)
# rangoli in front of the steps
img = bpy.data.images.load(f'{WORK}/rangoli.png')


def rg(s):
    t_ = s.n('ShaderNodeTexImage')
    t_.image = img
    u = s.n('ShaderNodeTexCoord').outputs['Generated']
    s.set(t_.inputs[0], u)
    n = s.ramp(s.noise(s.obj(), 40, 4, 0.7), [(0.34, 0.25), (0.5, 1.0)])
    al = s.math('MULTIPLY', t_.outputs[1], n)
    return s.mixsh(al, s.n('ShaderNodeBsdfTransparent').outputs[0], s.bsdf(t_.outputs[0], 0.95, None, 0.05))


rp = loc(A_, -0.35, -5.25)
u = np.linspace(-0.72, 0.72, 25)
U, V = np.meshgrid(u, u, indexing='ij')
H = height(rp[0] + U, rp[1] + V) + 0.012
M = MB()
M.sheet(np.stack([rp[0] + U, rp[1] + V, H], -1))
ro = M.obj('rangoli', material('rangoli', rg))
log('yard')

# ------------------------------------------------------------------ people and animals
put(woman('w1', '#C2185B', '#F2B81F', '#2E7D6B', 'pot', SK1, 0, 2), 0.15, -1.55, -0.55)
put(woman('w2', '#EE8F12', '#B3202A', '#8E2A5B', 'pot', SK3, 1.3, 1, ('#A9552F', '#D8A23A')), 1.35, -0.55, -0.42)
p = loc(W3, 0, 1.66)
put(woman('w3', '#1F8FA0', '#F0C34A', '#C2412D', 'well', SK3, 2), p[0], p[1], wr, dz=0.08)
R_ = MB()
h0 = np.array(loc(W3, 0, 0.125, gz(*W_) + 2.18))
h1 = np.array(loc(W3, 0, 1.24, gz(*W_) + 1.60))
R_.tube(
    [h0, (h0 + h1) / 2 + np.array([0, 0, -0.03]), h1, h1 + np.array([0.02, 0.02, -0.25]), np.array(loc(W3, 0.1, 1.3, gz(*W_) + 0.3))],
    0.012,
    5,
    srgb('#B99B6A'),
)
R_.obj('rope2', m_vcol('rope'))
put(woman('w4', '#7A2E8E', '#F1C232', '#E0752D', 'hip', SK2, 3), 2.2, 2.75, -0.55)
p = loc(CH, 0.25, -0.36)
put(man('m1', 'sit', turb='#E2501E', waist='#8C2F2A'), p[0], p[1], CH[2], z=gz(CH[0], CH[1]) - 0.02)
hc = gz(*T_) + 0.62
put(man('m2', 'cross', turb='#F0B429', skin=SK3), T_[0] - 1.75, T_[1] - 1.05, -0.95, z=hc)
put(man('m3', 'cross', turb=None, hair='#D9D4CC', kurta='#C7D3DA', waist='#B5482F'), T_[0] - 0.75, T_[1] - 1.85, 0.35, z=hc)
put(man('m4', 'sit', turb='#C2272D', kurta='#F3E3BE'), T_[0] + 0.95, T_[1] - 2.12, 0.22, z=gz(*T_) + 0.13)
put(man('m5', 'stand', turb='#D81B60', waist='#2F6B4F'), 2.55, 15.2, -0.15)
put(kid('k1', '#F2C230', '#274B7A', 'run'), 1.15, 6.6, -0.75)
hp = hoop()
put(hp, 0.62, 5.95, -0.75 + math.pi / 2)
put(kid('k2', '#3E9C6A', '#8A3A2A', 'run', SK2, seed=2), 1.95, 7.7, -0.70)
put(kid('k3', '#E0489A', '#E0489A', 'run', SK3, True), 1.0, 8.6, -0.5)
zr = hz + 0.35 + 3.15 + 0.06
p = loc(C_, 0.2, -1.7)
put(kid('k4', '#E8541E', '#3B4A5C', 'kite'), p[0], p[1], 2.7, 1.12, z=zr + 0.28)
K0 = np.array([p[0], p[1], zr + 1.0])
for nm, c1_, c2_, P1, rz, ty in (
    ('kite1', '#E3262E', '#F6C21C', (-7.6, 33.0, 12.6), 0.3, 0.5),
    ('kite2', '#2BA3B8', '#F3F0E6', (0.2, 44.0, 15.6), -0.4, -0.35),
    ('kite3', '#E85BA0', '#6A2FA0', (-19.5, 48.0, 17.2), 0.2, 0.3),
):
    k = kite(nm, c1_, c2_)
    k[0].matrix_world = TRS(P1, (0.25, ty, rz), 1.35)
put(cow('c1'), -2.05, 9.6, -0.40)
put(cow('c2', '#A0623A', '#4A2618', head=0.45, seed=5), 12.7, 9.7, 0.55, 0.98)
put(cow('calf', '#D9B58E', '#8B5E3C', '#5a5048', seed=9), -3.0, 11.3, -0.15, 0.60)
put(goat('g1'), 3.35, 14.4, -2.2)
put(goat('g2', '#D2C2AA', '#7A4A2C', 3, 0.35), 1.55, 14.0, -1.2)
put(goat('g3', '#7A4A2C', '#E9DECB', 6), 2.4, 13.3, -1.7)
for nm, bd, tl, rs, pk, x, y, rz in (
    ('h1', '#9A4A22', '#3A1E14', 0, 0, -1.55, -4.35, 0.5),
    ('h2', '#E8DFD0', '#D8CFC0', 0, 1, -2.35, -4.75, 2.8),
    ('h3', '#B5561E', '#15302A', 1, 0, -0.75, -4.75, 2.4),
    ('h4', '#7A3A1E', '#2A1610', 0, 1, -3.2, -4.25, -0.6),
    ('h5', '#A65A2C', '#3A1E14', 0, 1, -1.0, -3.75, -2.2),
):
    put(hen(nm, bd, tl, bool(rs), bool(pk)), x, y, rz, 1.12)
log('people')

# ------------------------------------------------------------------ washing line in front of the blue house
L0 = np.array(loc(C_, -2.2, -2.75, hz + 2.45))
L1 = np.array([0.35, 14.9, gz(0.35, 14.9) + 2.35])
ps = MB()
ps.tube([(L1[0], L1[1], gz(0.35, 14.9) - 0.1), (L1[0] + 0.03, L1[1], L1[2] + 0.15)], 0.035, 7, (1, 1, 1))
ps.obj('linepost', m_wood())
# ------------------------------------------------------------------ poles + wires
PL = [(0.62, 26.0), (-2.6, 41.0), (-7.4, 57.0), (-13.5, 74.5)]
tops = []
po = pole()
pcs = [po] + [clone(po) for _ in PL[1:]]
for (x, y), o in zip(PL, pcs):
    put(o, x, y, 0.05)
    tops.append((x, y, gz(x, y) + 7.2 - 0.27))
for k in range(len(PL) - 1):
    for dx in (-0.58, 0, 0.58):
        wire((tops[k][0] + dx, tops[k][1], tops[k][2]), (tops[k + 1][0] + dx, tops[k + 1][1], tops[k + 1][2]), 0.6, 0.013)
wire((tops[0][0] - 0.4, tops[0][1], tops[0][2] - 0.6), loc(C_, 2.7, 2.2, hz + 4.2), 0.35, 0.011)
wire((tops[0][0] + 0.4, tops[0][1], tops[0][2] - 0.6), loc(B_, -3.4, 0.2, gz(*B_[:2]) + 4.6), 0.25, 0.011)


# ------------------------------------------------------------------ fences, plants near homes
def gp(x, y):
    return (x, y, gz(x, y))


fence([gp(12.6, 4.6), gp(13.6, 8.5), gp(13.4, 12.0)], 1.05, seed=4)
fence([gp(4.4, 18.2), gp(3.95, 23.5)], 1.0, seed=6)
bn = banana('ban1', 3, 2.7)
bnc = [clone(bn) for _ in range(4)]
put(bn, -4.0, 8.9, 0, 0.9)
put(bnc[0], -11.3, 1.6, 1.3, 1.05)
put(bnc[1], 12.9, 24.0, 2.0, 1.1)
put(bnc[2], -7.6, 14.2, 2.4, 1.15)
put(bnc[3], 4.9, 25.2, 0.6, 1.0)
bg = bush('bougain', (1.0, 0.8, 1.15), 3600, (0.075, 0.05), flowers=560, seed=3)
p = loc(C_, -3.25, -2.6)
put([bg], p[0], p[1], 0.3, 1.15)
bg2 = clone([bg])
p = loc(B_, -4.1, -1.2)
put(bg2, p[0], p[1], 1.4, 0.95)
mg = bush('marig', (0.30, 0.30, 0.26), 420, (0.05, 0.02), flowers=46, fcol=('#F28C13', '#F7B71D', '#E5650C'), seed=5)
mgs = []
pts = [loc(A_, x, -4.15 + g.normal(0, 0.06)) for x in np.arange(-3.6, -1.4, 0.42)] + [
    loc(A_, x, -4.15 + g.normal(0, 0.06)) for x in np.arange(0.85, 3.7, 0.42)
]
scatter(
    'marigolds',
    [(p[0], p[1], gz(p[0], p[1])) for p in pts],
    np.stack([np.zeros(len(pts)), np.zeros(len(pts)), g.uniform(0, 6.28, len(pts))], 1),
    g.uniform(0.85, 1.2, len(pts)),
    [mg],
)
sh = [
    bush(
        f'shrub{k}',
        (0.55, 0.5, 0.42),
        1100,
        (0.075, 0.04),
        (('#5C8A33', '#7F9E42', '#3E6726'), ('#6E8B3C', '#A2A857', '#4B682B'), ('#4F7F3A', '#6F9A48', '#345C28'))[k],
        seed=30 + k,
    )
    for k in range(3)
]
cand = [
    (-10.6, -0.6),
    (-9.7, 7.9),
    (-4.9, 9.2),
    (-6.9, 10.4),
    (12.6, 3.2),
    (13.9, 6.2),
    (12.9, 13.6),
    (14.6, 15.0),
    (4.7, 20.4),
    (4.4, 22.2),
    (-7.0, 16.0),
    (-7.4, 21.5),
    (0.35, 23.8),
    (12.4, 18.4),
    (13.2, 20.3),
    (5.2, 30.0),
    (-1.2, 29.0),
    (0.5, 31.2),
    (-6.0, 24.0),
    (10.7, 28.2),
    (14.8, 28.5),
    (-12.6, 16.5),
    (-14.0, 9.5),
    (5.4, 31.3),
    (0.0, 46.0),
    (5.3, 42.8),
    (0.8, 58.8),
    (7.4, 58.0),
]
scatter(
    'shrubs',
    [(x, y, gz(x, y) - 0.03) for x, y in cand],
    np.stack([np.zeros(len(cand)), np.zeros(len(cand)), g.uniform(0, 6.28, len(cand))], 1),
    g.uniform(0.9, 1.7, len(cand)),
    sh,
)
log('plants')


# ------------------------------------------------------------------ grass + stones
def sample(n, x0, x1, y0, y1, dens):
    x = g.uniform(x0, x1, n).astype(np.float32)
    y = g.uniform(y0, y1, n).astype(np.float32)
    k = g.uniform(0, 1, n) < dens(x, y)
    return x[k], y[k]


def gdens(x, y):
    b_ = bare(x, y)
    n = fbm(np.stack([x * 0.45, y * 0.45], -1), 3, 41)
    d = (1 - smoothstep(0.15, 0.75, b_)) * smoothstep(0.28, 0.62, n)
    edge = np.exp(-(((b_ - 0.45) / 0.22) ** 2)) * 0.5
    for ty, x0, x1, y0, y1 in FIELDS:
        d = np.where((x > x0) & (x < x1) & (y > y0) & (y < y1), 0, d)
    return np.clip(np.maximum(d, edge * smoothstep(0.35, 0.6, n)), 0, 1)


tf = [
    tuft(
        f'tuft{k}',
        24,
        0.20 + 0.04 * (k % 4),
        0.085,
        seed=50 + k,
        cols=(('#8DA03F', '#B4AF58', '#71903A'), ('#A3A94E', '#CDBB70', '#82943E'), ('#C9B26A', '#D8C27E', '#A69A55'))[k % 3],
    )
    for k in range(8)
]
x, y = sample(42000, -16, 17, -9, 32, gdens)
x2, y2 = sample(16000, -45, 50, 30, 100, gdens)
x = np.concatenate([x, x2])
y = np.concatenate([y, y2])
sc = np.concatenate([g.uniform(0.6, 1.25, len(x) - len(x2)), g.uniform(1.2, 2.2, len(x2))])
ts = [
    tuft(
        f'short{k}',
        30,
        0.085 + 0.02 * k,
        0.13,
        (('#8E9E40', '#A9AC55', '#768F3A'), ('#A6A650', '#C4B56A', '#85953F'), ('#7F9A3C', '#9DAA50', '#6B8636'))[k % 3],
        0.008,
        seed=140 + k,
        lean=0.8,
    )
    for k in range(5)
]
xs_, ys_ = sample(
    90000,
    -14,
    14,
    -8,
    16,
    lambda x, y: np.clip(1 - smoothstep(0.10, 0.55, bare(x, y)), 0, 1) * (0.35 + 0.65 * fbm(np.stack([x * 0.9, y * 0.9], -1), 2, 71)),
)
scatter(
    'shortgrass',
    np.stack([xs_, ys_, height(xs_, ys_) - 0.005], 1),
    np.stack([g.normal(0, 0.12, len(xs_)), g.normal(0, 0.12, len(xs_)), g.uniform(0, 6.28, len(xs_))], 1),
    g.uniform(0.7, 1.35, len(xs_)),
    ts,
)
scatter(
    'grass',
    np.stack([x, y, height(x, y) - 0.01], 1),
    np.stack([g.normal(0, 0.1, len(x)), g.normal(0, 0.1, len(x)), g.uniform(0, 6.28, len(x))], 1),
    sc,
    tf,
)
log('grass', len(x))

fl = [flower('fw0', '#F7F2E8', 5, 1), flower('fw1', '#F7D046', 6, 2), flower('fw2', '#B568C9', 5, 3), flower('fw3', '#F7F2E8', 4, 4)]
xq, yq = sample(
    1500,
    -13,
    14,
    -8.5,
    6,
    lambda x, y: np.clip(1 - smoothstep(0.05, 0.40, bare(x, y)), 0, 1)
    * smoothstep(0.50, 0.66, fbm(np.stack([x * 0.7, y * 0.7], -1), 2, 93)),
)
scatter(
    'wildflowers',
    np.stack([xq, yq, height(xq, yq)], 1),
    np.stack([np.zeros(len(xq)), np.zeros(len(xq)), g.uniform(0, 6.28, len(xq))], 1),
    g.uniform(0.8, 1.3, len(xq)),
    fl,
)
log('flowers', len(xq))
st = []
for k in range(5):
    s_ = SDF()
    s_.ell((0, 0, 0), (0.06, 0.045, 0.032), srgb(('#A08C74', '#B7A48A', '#8B7864', '#C2B196', '#93806B')[k]), 0)
    st.append(s_.obj(f'stone{k}', 0.008, m_stone(), lambda P, k=k: (fbm(P * 24 + k * 7, 2, k) - 0.5) * 0.03))
x, y = sample(5200, -13, 14, -9, 30, lambda x, y: 0.25 + 0.75 * np.exp(-(((lane_mask(x, y) - 0.4) / 0.25) ** 2)))
scatter(
    'stones',
    np.stack([x, y, height(x, y) + 0.003], 1),
    g.uniform(-0.4, 0.4, (len(x), 3)) * [1, 1, 8],
    g.lognormal(-0.75, 0.55, len(x)).clip(0.15, 2.2),
    st,
)
# loose straw near the stacks and cart
sw = MB()
n = 1500
cx = g.choice(3, n, p=[0.45, 0.25, 0.30])
C = np.array([(6.9, -1.9), (15.0, 12.0), (13.6, 10.6)])[cx]
xy = C + g.normal(0, 1, (n, 2)) * np.array([(1.5, 0.9), (1.6, 1.4), (0.8, 0.6)])[cx]
a_ = g.uniform(0, 6.283, n)
T_v = np.stack([np.cos(a_), np.sin(a_), np.zeros(n)], 1)
Sv = np.stack([-np.sin(a_), np.cos(a_), np.zeros(n)], 1)
P0 = np.stack([xy[:, 0], xy[:, 1], height(xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32)) + 0.015], 1)
V, q, cc = strands(
    P0,
    T_v,
    Sv,
    np.tile([0, 0, 1.0], (n, 1)),
    g.uniform(0.12, 0.32, n),
    np.full(n, 0.010),
    g.uniform(0, 0.03, n),
    np.zeros(n),
    np.full(n, 1.15),
)
sw.add(V, q, None, cc)
sw.obj('litter', m_straw(), False)

# ------------------------------------------------------------------ fields
mu = [mustard(f'must{k}', 60 + k) for k in range(5)]
wh_ = [tuft(f'wheat{k}', 60, 0.62, 0.20, ('#7FA23C', '#9DB552', '#6A8E34'), 0.013, 70 + k, 0.28) for k in range(5)]
Pm, Pw = [], []
for ty, x0, x1, y0, y1 in FIELDS:
    far = y0 > 58
    sp = 0.42 if y0 < 40 else 0.52 if not far else 0.85
    gx, gy = np.meshgrid(np.arange(x0, x1, sp), np.arange(y0, y1, sp), indexing='ij')
    gx = gx.ravel() + g.uniform(-0.13, 0.13, gx.size)
    gy = gy.ravel() + g.uniform(-0.10, 0.10, gy.size)
    vis = np.abs(gx - 0.5) < (gy + 17) * 0.56 + 2
    keep = vis & (np.abs(lane_d(gx, gy)) > 2.3) & (g.uniform(0, 1, len(gx)) > 0.04)
    for hx_, hy_, r in ((-3.6, 30.8, 4.6), (10.5, 33.5, 5.0), (-2.6, 41, 0.6)):
        keep &= np.hypot(gx - hx_, gy - hy_) > r
    gx, gy = gx[keep], gy[keep]
    (Pm if ty == 'm' else Pw).append(
        np.stack([gx, gy, height(gx.astype(np.float32), gy.astype(np.float32)), np.full(len(gx), 1.0 if not far else 1.55)], 1)
    )
Pm = np.concatenate(Pm)
Pw = np.concatenate(Pw)
scatter(
    'mustard',
    Pm[:, :3],
    np.stack([np.zeros(len(Pm)), np.zeros(len(Pm)), g.uniform(0, 6.28, len(Pm))], 1),
    np.stack([Pm[:, 3], Pm[:, 3], g.uniform(0.85, 1.12, len(Pm))], 1),
    mu,
)
scatter(
    'wheat',
    Pw[:, :3],
    np.stack([np.zeros(len(Pw)), np.zeros(len(Pw)), g.uniform(0, 6.28, len(Pw))], 1),
    np.stack([Pw[:, 3], Pw[:, 3], g.uniform(0.85, 1.15, len(Pw))], 1),
    wh_,
)
log('fields', len(Pm), len(Pw))

# ------------------------------------------------------------------ distance: palms, trees, temple, hills
pv = [palm('pa', 10, 1, 1.1), palm('pb', 8.6, 5, 0.8), palm('pc', 9.2, 9, 0.6, 'date')]


def joined(obs, nm):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.object.join()
    obs[0].name = nm
    return obs[0]


pj = [joined(o, f'palmv{k}') for k, o in enumerate(pv)]
pp = [
    (-8.5, 47.0, 0, 1.1, 0.3),
    (-6.4, 49.5, 1, 1.05, 2.0),
    (-14.5, 46.5, 2, 1.0, 1.0),
    (13.5, 43.5, 0, 1.05, 4.0),
    (15.8, 45.0, 1, 1.1, 5.0),
    (12.2, 59.0, 2, 1.1, 0.2),
    (-3.0, 60.0, 0, 1.0, 3.3),
    (21.0, 48.0, 2, 1.1, 2.0),
    (-22.0, 58.0, 1, 1.1, 1.2),
    (28.0, 60.0, 0, 1.1, 0.5),
    (-1.2, 75.5, 1, 1.1, 2.2),
    (17.5, 74.0, 0, 1.05, 1.8),
    (-12, 76, 2, 1.1, 1.1),
]
scatter(
    'palms',
    [(x, y, gz(x, y) - 0.05) for x, y, *_ in pp],
    [(0, 0, r) for *_, r in pp],
    [s_ for *_, s_, _ in pp],
    pj,
    [k for _, _, k, *_ in pp],
)
nd = [
    joined(
        neem(
            f'far{k}',
            90 + k,
            7.5,
            34,
            1500,
            (('#5B8A34', '#94AE48', '#3E6A28'), ('#4F7A30', '#7C9A40', '#365C26'), ('#6B8F3E', '#A5B055', '#4B702C'))[k],
        ),
        f'fart{k}',
    )
    for k in range(3)
]
ft = []
for y0, n, lo, hi, sc0 in (
    (59.0, 5, -48, -9, 0.8),
    (46.0, 4, 17, 46, 0.75),
    (75.0, 9, -62, 0, 0.95),
    (73.5, 6, 16, 60, 0.95),
    (98.0, 26, -85, 85, 1.1),
    (112.0, 32, -98, 98, 1.25),
    (130.0, 38, -115, 115, 1.4),
    (155.0, 44, -135, 135, 1.6),
    (190.0, 52, -165, 165, 1.9),
):
    xq = np.linspace(lo, hi, n) + g.normal(0, (hi - lo) / n * 0.3, n)
    for x in xq:
        if abs(x - 7) < 5.5 and 60 < y0 < 100:
            continue
        ft.append((x, y0 + g.normal(0, 1.5 if y0 < 90 else 4), sc0 * g.uniform(0.7, 1.2)))
ft = np.array(ft)
scatter(
    'fartrees',
    np.stack([ft[:, 0], ft[:, 1], -ft[:, 2] * 1.15], 1),
    np.stack([np.zeros(len(ft)), np.zeros(len(ft)), g.uniform(0, 6.28, len(ft))], 1),
    np.stack([ft[:, 2] * 1.15, ft[:, 2] * 1.15, ft[:, 2]], 1),
    nd,
)
put(temple(), 7.6, 86.0, -0.08, 1.12)


# hills
def hill(M, yc, w, H, f, sd, x1):
    hx = np.linspace(-x1, x1, 520).astype(np.float32)
    t = np.linspace(-1, 1, 34).astype(np.float32)
    HX, TT = np.meshgrid(hx, t, indexing='ij')
    HY = yc + TT * w
    r_ = fbm(np.stack([hx * f + sd, np.full_like(hx, sd * 1.7)], -1), 5, sd, 0.42)
    r_ = 0.22 + 0.78 * np.clip((r_ - 0.25) / 0.5, 0, 1.1) ** 1.1
    n_ = fbm(np.stack([HX * f * 5, HY * f * 5], -1), 5, sd + 3, 0.55)
    HZ = H * r_[:, None] * np.clip(1 - TT**2, 0, 1) ** 0.75 * (0.80 + 0.40 * n_) - 1.5
    M.sheet(np.stack([HX, HY, HZ], -1), srgb('#7C7A4A'))


HM = MB()
hill(HM, 330, 80, 21, 0.0075, 41, 460)
hill(HM, 560, 130, 56, 0.0052, 8, 760)
hill(HM, 980, 200, 128, 0.0036, 23, 1300)
M = HM


def hm(s):
    p = s.pos()
    n = s.noise(p, 0.035, 6, 0.65)
    n2 = s.noise(p, 0.16, 5, 0.7)
    c = s.mix(s.ramp(n, [(0.35, 0.0), (0.65, 1.0)]), srgb('#5F6E35'), srgb('#9A8A58'))
    return s.bsdf(s.mix(s.ramp(n2, [(0.45, 0.0), (0.7, 0.8)]), c, srgb('#46552B')), 0.95, s.bump(n2, 0.8, 4.0), 0.05)


HM.obj('hills', material('hills', hm))
log('distance')

# ------------------------------------------------------------------ washing on the line
CP = MB()
d = L1 - L0
W_l = np.linalg.norm(d)
CP2 = MB()
tt = np.linspace(0, 1, 20)
PP = L0 + d * tt[:, None]
PP[:, 2] -= 0.12 * 4 * tt * (1 - tt)
CP2.tube(PP, 0.008, 4, (0.75, 0.7, 0.6), False)
CP2.obj('line', m_vcol('rope'))
for k, (u0, u1, c1_, c2_, hh) in enumerate(
    (
        (0.10, 0.30, '#E8B321', '#C22A2A', 1.35),
        (0.33, 0.50, '#D5307A', '#F3D25A', 1.25),
        (0.54, 0.66, '#F2EEE4', '#2B7F9E', 0.85),
        (0.69, 0.92, '#2E9C78', '#F0B52C', 1.4),
    )
):
    cloth_panel(
        CP,
        L0 + d * u0 - np.array([0, 0, 0.12 * 4 * u0 * (1 - u0)]),
        L0 + d * u1 - np.array([0, 0, 0.12 * 4 * u1 * (1 - u1)]),
        hh,
        srgb(c1_),
        srgb(c2_),
        k * 1.7,
        0.07,
    )
CP.obj('washing', m_cloth())
bpy.ops.wm.save_as_mainfile(filepath=f'{WORK}/scene.blend', compress=False)
log('saved')

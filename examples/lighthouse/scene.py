"""A lighthouse on the Kerala coast: a small scene that shows how a project is put together.

  python kit/run.py draft examples/lighthouse

The order is always the same: ground, buildings, small things, plants, save.
"""

import os

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
from toolkit import *
from materials import *
from homes import door_leaf, tile_slope
from trees import flower, palm, tuft
from figures import SK3, woman

g = np.random.default_rng(4)
WORK = os.environ['KIT_WORK']


# ---------------------------------------------------------------- the headland rises out of the sea
def shore(x, y):
    """1 inland, 0 out at sea"""
    n = (fbm(np.stack([x * 0.09, y * 0.09], -1), 4, 3) - 0.5) * 9
    return smoothstep(1.0, 0.0, (np.hypot((x - 1) / 1.25, (y - 13) / 1.0) + n - 17) / 7)


def path_mask(x, y):
    return smoothstep(1.25, 0.65, np.abs(x - (1.2 + 2.2 * np.sin(y * 0.16)) + (fbm(np.stack([x, y], -1), 2, 9) - 0.5))) * (y < 14)


def height(x, y):
    s = shore(x, y)
    bumps = (fbm(np.stack([x * 0.22, y * 0.22], -1), 4, 5) - 0.5) * 1.1
    knoll = 1.9 * np.exp(-(((x - 3) / 8) ** 2) - ((y - 15) / 7) ** 2)
    return -2.6 + s * (3.4 + bumps + knoll) - 0.05 * path_mask(x, y)


def z(x, y):
    return float(height(np.array([x], np.float32), np.array([y], np.float32))[0])


def ground_mat():
    def b(s):
        p = s.pos()
        m = s.sep(s.attr('mask', 'Vector'))
        n1, n2 = s.noise(p, 0.6, 5, 0.6), s.noise(p, 7, 6, 0.65)
        grass = s.mix(s.ramp(n1, [(0.35, 0.0), (0.65, 1.0)]), srgb('#6F8A3C'), srgb('#9FA552'))
        rock = s.mix(s.ramp(n2, [(0.35, 0.0), (0.7, 1.0)]), srgb('#6E665C'), srgb('#A79C8B'))
        col = s.mix(s.ramp(s.sep(p)[2], [(0.0, 0.0), (0.35, 1.0)]), rock, grass)  # rock near the water
        col = s.mix(m[0], col, srgb('#C8AE86'))
        return s.bsdf(col, 0.95, s.bump(n2, 0.6, 0.06), 0.1)

    return material('ground', b)


def ground_mask(x, y):
    return np.stack([path_mask(x, y), np.zeros_like(x), np.zeros_like(x)], 1)


terrain('ground', height, ground_mat(), ground_mask, x=(-60, -16, 16, 60), y=(-10, -9, 26, 70), step=0.09)


def sea_mat():
    def b(s):
        p = s.pos()
        h = s.math('ADD', s.noise(s.map(p, (1, 2.4, 1)), 0.7, 6, 0.6), s.noise(s.map(p, (1, 3.5, 1)), 0.10, 4, 0.5))
        near = s.ramp(s.math('MULTIPLY', s.sep(p)[1], 0.004), [(0.02, 0.0), (0.55, 1.0)])  # greener close by, bluer far out
        return s.bsdf(s.mix(near, srgb('#2F7F86'), srgb('#3F6F94')), 0.32, s.bump(h, 0.6, 0.35), 0.16)

    return material('sea', b)


mesh_np('sea', [[-3000, -60, 0], [3000, -60, 0], [3000, 2900, 0], [-3000, 2900, 0]], np.array([[0, 1, 2, 3]]), sea_mat())

# ---------------------------------------------------------------- the lighthouse
LX, LY = 3.2, 15.5
base = z(LX, LY)
white, red = np.array(srgb('#F3EDE2')[:3]), np.array(srgb('#B8322A')[:3])
T = MB()
zz = np.linspace(0, 9.5, 58)
r = 1.75 - 0.72 * (zz / 9.5) ** 0.85
prof = np.stack([r, zz], 1)
T.lathe(prof, 48, col=white)
band = (np.arange(len(zz)) // 12) % 2 == 1
T.c[-1] = np.repeat(np.where(band[:, None], red, white), 48, 0).astype(np.float32)  # red and white bands
T.lathe([(1.75, 0), (2.1, 0), (2.1, 0.35), (1.7, 0.4)], 48, col=white * 0.9)
T.lathe([(1.0, 9.4), (1.55, 9.5), (1.55, 9.66), (1.0, 9.7)], 48, col=red * 0.8)
for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
    T.tube([(1.45 * np.cos(a), 1.45 * np.sin(a), 9.66), (1.45 * np.cos(a), 1.45 * np.sin(a), 10.4)], 0.02, 5, (0.12, 0.12, 0.13))
ring = np.linspace(0, 2 * np.pi, 49)
for h in (10.05, 10.4):
    T.tube(np.stack([1.45 * np.cos(ring), 1.45 * np.sin(ring), np.full(49, h)], 1), 0.022, 5, (0.12, 0.12, 0.13), False)
T.lathe([(0.95, 11.0), (1.02, 11.0), (0.72, 11.45), (0.12, 11.85), (0.10, 12.1), (0.001, 12.15)], 32, col=red)
for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
    T.tube([(0.86 * np.cos(a), 0.86 * np.sin(a), 9.7), (0.86 * np.cos(a), 0.86 * np.sin(a), 11.02)], 0.035, 6, (0.12, 0.12, 0.13))
for h, a in ((2.6, -1.9), (5.2, -1.2), (7.6, -1.8)):
    rr = 1.75 - 0.72 * (h / 9.5) ** 0.85
    T.box((rr * np.cos(a), rr * np.sin(a), h), (0.16, 0.42, 0.62), (0, 0, a), (0.03, 0.035, 0.05), 0.02)
place(T.obj('tower', m_vcol('tower', 0.6, 0.3, 0.07, 0.15, 6)), (LX, LY, base - 0.1))
glow = material('lamp', lambda s: s.addsh(s.bsdf(srgb('#FFD27A'), 0.3), s.n('ShaderNodeEmission').outputs[0]))
glow.node_tree.nodes['Emission'].inputs[0].default_value, glow.node_tree.nodes['Emission'].inputs[1].default_value = (1, 0.72, 0.32, 1), 9
L = MB()
L.lathe([(0.001, 9.75), (0.42, 9.8), (0.50, 10.35), (0.42, 10.9), (0.001, 10.95)], 24)
place(L.obj('tower_lamp', glow), (LX, LY, base - 0.1))

# ---------------------------------------------------------------- the keeper's cottage
CX, CY = -5.2, 14.0
cz = z(CX, CY) - 0.15
s = SDF()
s.box((0, 0, 1.2), (2.6, 1.7, 1.4), 0.04, srgb('#EFE7D8'), 0)
s.box((-0.4, -1.7, 0.95), (0.48, 0.25, 0.98), 0.02, srgb('#EFE7D8'), 0.02, op='s')
s.box((1.35, -1.7, 1.35), (0.45, 0.2, 0.42), 0.02, srgb('#EFE7D8'), 0.02, op='s')
place(
    s.obj(
        'cottage_walls', 0.04, m_plaster('cottage', '#EFE7D8', '#4C7A8C', 0.55, '#F7F2E8', 0.4), lambda p: (fbm(p * 1.4, 3, 2) - 0.5) * 0.04
    ),
    (CX, CY, cz),
)
W = MB()
door_leaf(W, 0.86, 1.86, np.array(srgb('#2F6E86')[:3]), -0.83, -1.56, 0.04)
W.box((1.35, -1.6, 1.35), (0.86, 0.06, 0.80), col=(0.02, 0.025, 0.03))
for dx in (-0.43, 0, 0.43):
    W.box((1.35 + dx, -1.66, 1.35), (0.05, 0.05, 0.84), col=(0.75, 0.72, 0.66))
W.box((1.9, 0.35, 3.9), (0.55, 0.55, 1.5), col=(0.35, 0.16, 0.10), bev=0.03)
place(W.obj('cottage_wood', m_paint_v()), (CX, CY, cz))
R_ = MB()
tile_slope(R_, (-2.95, 0, 4.0), (2.95, 0, 4.0), (-2.95, -2.15, 2.35), (2.95, -2.15, 2.35), seed=1)
tile_slope(R_, (-2.95, 0, 4.0), (2.95, 0, 4.0), (-2.95, 2.15, 2.35), (2.95, 2.15, 2.35), seed=2)
R_.add(
    [(-2.6, -1.7, 2.55), (-2.6, 1.7, 2.55), (-2.6, 0, 3.9), (2.6, -1.7, 2.55), (2.6, 1.7, 2.55), (2.6, 0, 3.9)],
    None,
    [[0, 1, 2], [3, 5, 4]],
    srgb('#EFE7D8'),
)
place(R_.obj('cottage_roof', m_clay()), (CX, CY, cz))

# ---------------------------------------------------------------- small things
fx = np.arange(-11.5, 11.5, 0.42)
F = MB()
fy = 5.6 + 1.1 * np.sin(fx * 0.35)
gap = np.abs(fx - (1.2 + 2.2 * np.sin(5.9 * 0.16))) > 1.5
for a, b in zip(fx[gap], fy[gap]):
    h = z(a, b)
    F.box(
        (a, b, h + 0.45),
        (0.10, 0.035, 1.0),
        (g.normal(0, 0.03), g.normal(0, 0.03), g.normal(0, 0.1)),
        np.ones(3) * g.uniform(0.85, 1.05),
        0.008,
    )
for k in range(len(fx) - 1):
    if gap[k] and gap[k + 1]:
        for up in (0.30, 0.70):
            F.beam(
                (fx[k], fy[k] + 0.03, z(fx[k], fy[k]) + up),
                (fx[k + 1], fy[k + 1] + 0.03, z(fx[k + 1], fy[k + 1]) + up),
                0.03,
                0.07,
                (0.95, 0.95, 0.95),
            )
F.obj('fence', m_vcol('whitewood', 0.8, 0.2, 0.15, 0.3, 12))
for n_, (a, b, k) in enumerate(
    ((-9.4, 8.4, 0.95), (-8.3, 7.7, 0.55), (8.7, 10.2, 1.05), (9.9, 9.4, 0.6), (-4.0, -3.4, 0.45), (5.2, -2.2, 0.6))
):
    s = SDF()
    s.ell((0, 0, 0), (0.95 * k, 0.75 * k, 0.62 * k), srgb('#8C8276'), 0)
    place(s.obj(f'rock{n_}', 0.05, m_stone(), lambda p, q=n_: (fbm(p * 1.6 + q * 9, 4, q) - 0.5) * 0.55), (a, b, z(a, b) + 0.1), n_)
place(woman('keeper', '#C8452F', '#F1C232', '#2E6F7E', 'hip', SK3, 2), (0.9, 6.6, z(0.9, 6.6)), 0.4)
B = MB()
u, v = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(0, 1, 15), indexing='ij')
hull = np.stack([u * 2.1, (v - 0.5) * 1.5 * (1 - np.abs(u) ** 2.4), -0.12 + 0.62 * np.abs(2 * v - 1) ** 1.6 + 0.30 * u * u], -1)
B.sheet(hull, srgb('#2E6F9E'))
B.sheet(hull * [0.97, 0.94, 1] + [0, 0, 0.04], srgb('#C9A679'))
B.tube([(0.2, 0, 0.1), (0.2, 0, 4.3)], 0.045, 8, srgb('#8A6A48'))
a, b = np.meshgrid(np.linspace(0, 1, 14), np.linspace(0, 1, 20), indexing='ij')  # a triangular sail, filled by the wind
B.sheet(np.stack([0.15 - a * 2.0 * (1 - b), 0.45 * np.sin(np.pi * a) * (1 - b), 0.75 + 3.4 * b], -1), srgb('#F6EBD6'))
place(B.obj('boat', m_vcol('boatpaint', 0.7, 0.2, 0.08)), (-24.0, 47.0, 0.05), 0.35, 1.5)
for k, (a, b, h, lean) in enumerate(((-9.6, 17.5, 8.4, 1.4), (-8.2, 20.0, 9.6, 1.1), (9.4, 19.0, 9.0, 1.3), (11.6, 17.2, 7.4, 1.5))):
    place(palm(f'palm{k}', h, 11 + k, lean), (a, b, z(a, b) - 0.1))


# ---------------------------------------------------------------- grass and flowers
def scatter_on(name, n, make, dens, size):
    a, b = g.uniform(-22, 24, n).astype(np.float32), g.uniform(-9, 32, n).astype(np.float32)
    h = height(a, b)
    keep = (
        (h > 0.45)
        & (path_mask(a, b) < 0.25)
        & (g.uniform(0, 1, n) < dens(a, b))
        & (np.hypot(a - LX, b - LY) > 2.2)
        & ~((np.abs(a - CX) < 2.8) & (np.abs(b - CY) < 1.9))
    )
    a, b, h = a[keep], b[keep], h[keep]
    rot = np.stack([g.normal(0, 0.1, len(a)), g.normal(0, 0.1, len(a)), g.uniform(0, 6.28, len(a))], 1)
    scatter(name, np.stack([a, b, h - 0.01], 1), rot, g.uniform(*size, len(a)), make)


greens = (('#7F9A3C', '#A9AC55', '#6B8636'), ('#94A34A', '#C2B36A', '#7A8F3C'))
scatter_on(
    'grass',
    60000,
    [tuft(f't{k}', 26, 0.16 + 0.05 * k, 0.12, greens[k % 2], seed=k) for k in range(5)],
    lambda a, b: 0.35 + 0.65 * fbm(np.stack([a * 0.5, b * 0.5], -1), 2, 7),
    (0.7, 1.5),
)
scatter_on(
    'flowers',
    1500,
    [flower('f0', '#F4F0E6', 5, 1), flower('f1', '#E58BB0', 5, 2), flower('f2', '#F5CF4B', 5, 3)],
    lambda a, b: smoothstep(0.5, 0.65, fbm(np.stack([a * 0.6, b * 0.6], -1), 2, 17)),
    (0.9, 1.5),
)

bpy.ops.wm.save_as_mainfile(filepath=f'{WORK}/scene.blend')

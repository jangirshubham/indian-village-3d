"""Everyday things: well, cart, cot, pump, bicycle, fences, poles, kites."""

from toolkit import *
from materials import *
from homes import strands, door_leaf
from trees import bush


def well(r=1.15, h=0.80):
    """stone well with a pulley and rope on a wooden frame"""
    obs = []
    g = np.random.default_rng(5)
    S = MB()
    pal = [np.array(srgb(c)[:3]) for c in ('#A4886A', '#8F7459', '#B59A7C', '#7F6A54')]
    for ring in range(5):
        n = 20
        z = 0.08 + ring * 0.155
        for i in range(n):
            a = (i + 0.5 * (ring % 2)) * 2 * math.pi / n + g.normal(0, 0.01)
            w = 2 * math.pi * r / n * 0.955
            S.box(
                (math.cos(a) * (r - 0.13), math.sin(a) * (r - 0.13), z),
                (0.27 + g.uniform(-0.02, 0.03), w, 0.145),
                (g.normal(0, 0.02), g.normal(0, 0.02), a),
                pal[g.integers(4)],
                0.025,
            )
    obs.append(S.obj('well_stones', m_stone(), False))
    P = MB()
    a = np.linspace(0, 2 * np.pi, 49)
    pr = np.array(
        [(r - 0.30, 0.84), (r - 0.30, 0.90), (r - 0.27, 0.925), (r + 0.03, 0.925), (r + 0.06, 0.90), (r + 0.06, 0.845), (r + 0.03, 0.83)]
    )
    P.lathe(pr, 48, col=srgb('#EFE4D0'))
    obs.append(P.obj('well_rim', m_plaster('rim', '#EFE4D0', stain=0.5)))
    K = MB()
    K.lathe([(r - 0.31, 0.9), (r - 0.31, -0.5)], 32, col=(0.02, 0.02, 0.02))
    K.lathe([(0.001, 0.05), (r - 0.2, 0.05)], 32)
    obs.append(K.obj('well_in', m_flat('darkw', '#1A1613')))
    A = SDF()

    def f(p):
        d = np.stack([np.hypot(p[:, 0], p[:, 1]) - r - 0.95, np.abs(p[:, 2]) - 0.10], 1) + 0.04
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - 0.04

    A.fn(f, (-r - 1, -r - 1, -0.1), (r + 1, r + 1, 0.1), srgb('#A99A86'), 0)
    obs.append(A.obj('well_apron', 0.035, m_mud(), lambda p: (fbm(p * 1.5, 3, 77) - 0.5) * 0.05))
    W = MB()
    for sx in (-1, 1):
        W.tube([(sx * (r - 0.05), 0, 0.0), (sx * (r - 0.06), 0.0, 1.4), (sx * (r - 0.10), 0.01, 2.55)], [0.085, 0.075, 0.065], 9)
    W.tube([(-r - 0.28, 0, 2.42), (0, 0.01, 2.45), (r + 0.28, 0, 2.42)], [0.06, 0.065, 0.06], 9)
    obs.append(W.obj('well_frame', m_wood()))
    Q = MB()
    Q.lathe(
        [(0.02, -0.035), (0.15, -0.035), (0.155, -0.02), (0.12, 0), (0.155, 0.02), (0.15, 0.035), (0.02, 0.035)],
        20,
        TRS((0, 0, 2.18), (0, math.pi / 2, 0)),
        (0.18, 0.15, 0.13),
    )
    Q.tube([(0, 0, 2.42), (0, 0, 2.18)], 0.015, 6, (0.15, 0.13, 0.12))
    rp = srgb('#B99B6A')[:3]
    Q.tube([(0, 0.125, 2.18), (0, 0.14, 1.2), (0, 0.13, 0.3)], 0.013, 6, rp)
    an = np.linspace(0, np.pi, 9)
    Q.tube(np.stack([np.zeros(9), np.cos(an) * 0.125, 2.18 + np.sin(an) * 0.125], 1), 0.013, 6, rp)
    obs.append(Q.obj('well_pulley', m_vcol('rope', 0.8, 0.2, 0.15, 0.3, 60)))
    return obs


def charpai(name='charpai', L=1.95, W=1.02, h=0.46):
    """rope cot"""
    F = MB()
    w = (1, 1, 1)
    obs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            F.lathe(
                [
                    (0.001, 0),
                    (0.032, 0),
                    (0.038, 0.03),
                    (0.028, 0.10),
                    (0.045, 0.20),
                    (0.050, 0.30),
                    (0.042, 0.37),
                    (0.052, 0.42),
                    (0.052, 0.50),
                    (0.035, 0.56),
                    (0.001, 0.57),
                ],
                12,
                TRS((sx * L / 2, sy * W / 2, 0)),
            )
        F.tube([(sx * L / 2, -W / 2, h), (sx * L / 2, W / 2, h)], 0.030, 9)
    for sy in (-1, 1):
        F.tube([(-L / 2, sy * W / 2, h - 0.01), (L / 2, sy * W / 2, h - 0.01)], 0.030, 9)
    obs.append(F.obj(name + '_f', m_wood('wood_red', '#6A2E1B', '#A65A34')))
    S = MB()
    c1 = srgb('#E8D9B8')[:3]
    c2 = srgb('#C9473A')[:3]
    c3 = srgb('#2F7D8C')[:3]
    a, b = L / 2 - 0.02, W / 2 - 0.02

    def sag(x, y):
        return h - 0.035 - 0.055 * (1 - (x / a) ** 2) * (1 - (y / b) ** 2)

    k = 0
    for d in np.arange(-(a + b), a + b, 0.052):
        for sg in (1, -1):
            t = np.linspace(-b, b, 7)
            x = d + t * sg
            m = np.abs(x) <= a
            if m.sum() < 2:
                continue
            x = x[m]
            y = t[m]
            z = sag(x, y) + (0.004 if (k + (sg > 0)) % 2 else -0.004)
            q = np.array([1 / 1.414, -sg / 1.414]) * 0.021
            col = c1 if (k % 5) else (c2 if sg > 0 else c3)
            S.sheet(np.stack([np.stack([x - q[0], y - q[1], z], 1), np.stack([x + q[0], y + q[1], z], 1)], 0), col)
        k += 1
    obs.append(S.obj(name + '_w', m_cloth()))
    return obs


def wheel(mb, c, r=0.68, axis='y', spokes=12, w=0.09, col=(1, 1, 1), iron=(0.10, 0.09, 0.085)):
    """wooden cart wheel, added to mb"""
    M = TRS(c, (math.pi / 2, 0, 0)) if axis == 'y' else TRS(c, (0, math.pi / 2, 0))
    m = MB()
    m.lathe([(r - 0.10, -w / 2), (r - 0.015, -w / 2), (r - 0.015, w / 2), (r - 0.10, w / 2), (r - 0.10, -w / 2)], 40, col=col)
    m.lathe([(r - 0.016, -w / 2 - 0.004), (r, -w / 2 - 0.004), (r, w / 2 + 0.004), (r - 0.016, w / 2 + 0.004)], 40, col=iron)
    m.lathe(
        [(0.001, -0.15), (0.06, -0.15), (0.085, -0.10), (0.115, -0.05), (0.115, 0.05), (0.085, 0.10), (0.06, 0.15), (0.001, 0.15)],
        16,
        col=col,
    )
    for i in range(spokes):
        a = i * 2 * math.pi / spokes
        m.beam(
            (math.cos(a) * 0.10, math.sin(a) * 0.10, 0), (math.cos(a) * (r - 0.09), math.sin(a) * (r - 0.09), 0), 0.055, 0.045, col, 0.01
        )
    m.xform(M)
    b = mb.n
    mb.v += m.v
    mb.c += m.c
    mb.q += [q + b for q in m.q]
    mb.t += [t + b for t in m.t]
    mb.n += m.n


def cart(load=True):
    """bullock cart, shafts towards +x"""
    M = MB()
    w = (1, 1, 1)
    obs = []
    z = 0.86
    tilt = -0.115
    for i in range(9):
        M.box((0, -0.56 + i * 0.14, z), (2.3, 0.125, 0.045), col=np.array(w) * R.uniform(0.8, 1.1), bev=0.006)
    for sy in (-1, 1):
        M.box((0, sy * 0.60, z - 0.06), (2.4, 0.10, 0.11), col=w, bev=0.012)
        M.box((0, sy * 0.64, z + 0.52), (2.3, 0.055, 0.055), col=w, bev=0.012)
        M.box((0, sy * 0.64, z + 0.28), (2.3, 0.04, 0.04), col=w, bev=0.01)
    for x in np.linspace(-1.05, 1.05, 6):
        for sy in (-1, 1):
            M.box((x, sy * 0.64, z + 0.28), (0.045, 0.045, 0.56), col=w, bev=0.008)
    M.box((0, 0, z - 0.14), (0.13, 1.50, 0.13), col=w, bev=0.015)
    for sy in (-1, 1):
        M.beam((1.0, sy * 0.50, z - 0.06), (3.15, sy * 0.10, z + 0.03), 0.085, 0.085, w, 0.015)
    M.xform(Matrix.Translation((0, 0, z - 0.14)) @ Matrix.Rotation(-tilt, 4, 'Y') @ Matrix.Translation((0, 0, -z + 0.14)))
    wheel(M, (0, -0.82, 0.70), 0.70)
    wheel(M, (0, 0.82, 0.70), 0.70)
    y0 = 0.555
    M.tube(
        [(3.02, -0.82, y0), (3.05, -0.4, y0 + 0.05), (3.05, 0, y0 + 0.03), (3.05, 0.4, y0 + 0.05), (3.02, 0.82, y0)],
        [0.045, 0.055, 0.06, 0.055, 0.045],
        9,
    )
    M.box((2.55, 0, 0.32), (0.10, 0.10, 0.64), (0, 0.12, 0), w, 0.01)
    obs.append(M.obj('cart', m_wood()))
    if load:
        g = np.random.default_rng(3)
        n = 5200
        u = norm(g.normal(0, 1, (n, 3)))
        u[:, 2] = np.abs(u[:, 2])
        P = u * np.array([1.08, 0.60, 0.72]) * g.uniform(0.82, 1.02, (n, 1))
        P[:, 2] += z + 0.06 - P[:, 0] * tilt * -1
        T = norm(np.cross(u, g.normal(0, 1, (n, 3))) + np.array([0, 0, -0.35]))
        S = norm(np.cross(T, u))
        N = norm(np.cross(S, T))
        V, q, cc = strands(
            P, T, S, N, g.uniform(0.25, 0.55, n), g.uniform(0.010, 0.018, n), np.zeros(n), g.uniform(0, 0.10, n), np.full(n, 1.12)
        )
        H = MB()
        H.add(V, q, None, cc)
        obs.append(H.obj('cart_hay', m_straw(), False))
        I = SDF()
        I.ell((0, 0, z + 0.06), (1.0, 0.55, 0.66), srgb('#9A7A48'), 0)
        obs.append(I.obj('cart_core', 0.05, m_mud()))
    return obs


def haystack(name='stack', r=1.5, h=2.9, seed=2, dens=9000):
    """conical haystack"""
    g = np.random.default_rng(seed)
    n = dens

    def rad(t):
        return r * (np.sin(np.clip(1 - t, 0, 1) * np.pi / 2) ** 0.62) * (1 - 0.22 * np.clip(0.28 - t, 0, 1) / 0.28)

    t = g.uniform(0, 1, n) ** 1.25
    a = g.uniform(0, 6.283, n)
    rr = rad(t)
    e = 1e-2
    dr = (rad(np.clip(t + e, 0, 1)) - rad(np.clip(t - e, 0, 1))) / (2 * e) / h
    ca, sa = np.cos(a), np.sin(a)
    P = np.stack([rr * ca, rr * sa, t * h], 1)
    T = norm(np.stack([-dr * ca, -dr * sa, np.full(n, -1.0)], 1) + g.normal(0, 0.22, (n, 3)))
    O = norm(np.stack([ca, sa, -dr], 1))
    S = norm(np.cross(T, O))
    N = norm(np.cross(S, T))
    N = N * np.sign((N * O).sum(1, keepdims=True))
    V, q, cc = strands(
        P,
        T,
        S,
        N,
        g.uniform(0.3, 0.65, n),
        g.uniform(0.012, 0.022, n),
        g.uniform(0.0, 0.08, n),
        g.uniform(0, 0.08, n),
        0.85 + 0.3 * fbm(P * 1.2, 3, seed),
    )
    V[:, 2] = np.maximum(V[:, 2], 0.01)
    M = MB()
    M.add(V, q, None, cc)
    C = MB()
    tt = np.linspace(0, 1, 16)
    C.lathe(np.stack([rad(tt) * 0.97 + 0.001, tt * h], 1), 24, col=srgb('#8F7040'))
    C.tube([(0, 0, h * 0.9), (0.02, 0, h + 0.45)], 0.03, 6, srgb('#7A5A35'))
    return [M.obj(name, m_straw(), False), C.obj(name + '_c', m_mud())]


def handpump():
    """blue hand pump on a concrete slab"""
    M = MB()
    b = srgb('#2C6FA6')[:3]
    g = srgb('#8E938F')[:3]
    for i in range(3):
        a = i * 2.094 + 0.4
        M.beam((math.cos(a) * 0.34, math.sin(a) * 0.34, 0.0), (math.cos(a) * 0.09, math.sin(a) * 0.09, 0.52), 0.05, 0.05, b, 0.01)
    M.lathe(
        [(0.09, 0.1), (0.09, 0.62), (0.13, 0.62), (0.13, 0.66), (0.085, 0.66), (0.085, 1.12), (0.14, 1.12), (0.14, 1.16), (0.001, 1.16)],
        16,
        col=b,
    )
    M.tube([(0, -0.08, 0.92), (0, -0.36, 0.92), (0, -0.42, 0.84)], 0.032, 9, b)
    M.box((0, 0.04, 1.30), (0.17, 0.44, 0.30), col=b, bev=0.02)
    M.tube([(0, 0.18, 1.34), (0, 0.55, 1.50), (0, 1.35, 0.98)], [0.028, 0.024, 0.020], 8, g)
    P = MB()
    P.lathe([(0.001, 0.0), (0.95, 0), (0.95, 0.09), (0.90, 0.12), (0.001, 0.10)], 28, col=srgb('#B5A893'))
    return [M.obj('pump', m_paint_v()), P.obj('pump_apron', m_vcol('cement', 0.9, 0.15, 0.18, 0.35, 9))]


def bicycle():
    """old roadster on its stand"""
    M = MB()
    k = (0.02, 0.02, 0.022)
    g = (0.55, 0.54, 0.52)
    bl = srgb('#15324A')[:3]
    r = 0.34
    for x in (-0.52, 0.52):
        a = np.linspace(0, 6.283, 41)
        M.tube(np.stack([x + np.cos(a) * r, np.zeros(41), r + np.sin(a) * r], 1), 0.018, 7, k, False)
        M.tube(np.stack([x + np.cos(a) * (r - 0.025), np.zeros(41), r + np.sin(a) * (r - 0.025)], 1), 0.009, 5, g, False)
        for i in range(18):
            b = i * 6.283 / 18
            M.tube([(x, 0, r), (x + math.cos(b) * (r - 0.02), 0, r + math.sin(b) * (r - 0.02))], 0.0028, 3, g, False)
        a = np.linspace(0.3, 2.6, 16)
        M.tube(np.stack([x + np.cos(a) * (r + 0.04), np.zeros(16), r + np.sin(a) * (r + 0.04)], 1), 0.014, 5, bl, False)
    bb = (-0.06, 0, 0.30)
    st = (-0.20, 0, 0.82)
    hd = (0.36, 0, 0.84)
    for a, b, w in (
        (bb, st, 0.016),
        (bb, (0.38, 0, 0.74), 0.016),
        (st, hd, 0.014),
        ((-0.52, 0, r), bb, 0.011),
        ((-0.52, 0, r), st, 0.010),
        ((0.52, 0, r), (0.34, 0, 0.92), 0.013),
    ):
        M.tube([a, b], w, 7, bl)
    M.tube([(0.34, 0, 0.92), (0.31, 0, 1.03)], 0.013, 6, g)
    M.tube([(0.16, -0.27, 1.02), (0.27, -0.24, 1.05), (0.31, 0, 1.04), (0.27, 0.24, 1.05), (0.16, 0.27, 1.02)], 0.012, 6, g)
    M.box((-0.23, 0, 0.93), (0.25, 0.15, 0.055), col=(0.05, 0.03, 0.02), bev=0.02)
    M.tube([st, (-0.22, 0, 0.92)], 0.012, 6, g)
    M.box((-0.55, 0, 0.74), (0.42, 0.13, 0.02), col=g)
    M.lathe([(0.001, -0.012), (0.09, -0.012), (0.09, 0.012), (0.001, 0.012)], 16, TRS(bb, (math.pi / 2, 0, 0)), g)
    return [M.obj('bicycle', m_vcol('bike', 0.35, 0.5, 0.05))]


def pole(name='pole', h=7.2):
    """concrete electricity pole with crossbars and insulators"""
    M = MB()
    c = srgb('#B3A898')[:3]
    M.box((0, 0, h / 2), (0.20, 0.16, h), col=c, bev=0.02)
    M.box((0, 0, h - 0.45), (1.35, 0.08, 0.09), col=(0.30, 0.29, 0.28), bev=0.01)
    M.box((0, 0, h - 1.05), (0.9, 0.07, 0.08), col=(0.30, 0.29, 0.28), bev=0.01)
    for x in (-0.58, 0, 0.58):
        M.lathe(
            [(0.001, 0), (0.03, 0), (0.045, 0.03), (0.03, 0.06), (0.045, 0.09), (0.02, 0.13), (0.001, 0.13)],
            9,
            TRS((x, 0, h - 0.40)),
            srgb('#E8E2D6'),
        )
    return [M.obj(name, m_vcol('cement', 0.9, 0.15, 0.18, 0.35, 9))]


def wire(a, b, sag=0.55, r=0.010):
    """sagging wire from a to b"""
    t = np.linspace(0, 1, 26)
    a = np.array(a, float)
    b = np.array(b, float)
    P = a + (b - a) * t[:, None]
    P[:, 2] -= sag * 4 * t * (1 - t)
    M = MB()
    M.tube(P, r, 4, (0.03, 0.03, 0.03), False)
    return M.obj('wire', m_flat('wire', '#1D1B1A'))


def fence(pts, h=1.05, gap=0.13, seed=1):
    """rough stick fence along points"""
    g = np.random.default_rng(seed)
    M = MB()
    pts = np.array(pts, float)
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.linalg.norm(b - a)
        n = int(L / gap)
        for i in range(n):
            p = a + (b - a) * (i + g.uniform(-0.2, 0.2)) / n
            hh = h * g.uniform(0.82, 1.18)
            lx, ly = g.normal(0, 0.035, 2)
            M.tube(
                [(p[0], p[1], p[2] - 0.05), (p[0] + lx * 0.5, p[1] + ly * 0.5, p[2] + hh * 0.5), (p[0] + lx, p[1] + ly, p[2] + hh)],
                [0.021, 0.018, 0.012],
                5,
                np.ones(3) * g.uniform(0.65, 1.2),
            )
        for z in (0.35, 0.78):
            M.tube(
                [
                    a + np.array([0, 0.02, h * z]),
                    (a + b) / 2 + np.array([0, 0.02, h * z + g.uniform(-0.03, 0.03)]),
                    b + np.array([0, 0.02, h * z]),
                ],
                0.017,
                5,
                np.ones(3) * 0.95,
            )
    return [M.obj('fence', m_wood('stick', '#5E4630', '#96785A'))]


def kite(name, c1, c2):
    """paper kite with a tail"""
    M = MB()
    M.add([(0, 0, 0.42), (-0.40, 0, 0.02), (0, 0, -0.42), (0.40, 0, 0.02), (0, 0.05, 0.02)], None, [[0, 1, 4], [1, 2, 4]], srgb(c1))
    M.add([(0, 0, 0.42), (-0.40, 0, 0.02), (0, 0, -0.42), (0.40, 0, 0.02), (0, 0.05, 0.02)], None, [[2, 3, 4], [3, 0, 4]], srgb(c2))
    M.add([(0, 0, -0.40), (-0.10, 0, -0.58), (0.10, 0, -0.58)], None, [[0, 1, 2]], srgb(c1))
    return [M.obj(name, m_cloth(), False)]


def tulsi():
    """tulsi plant in a small white altar"""
    M = MB()
    w = srgb('#EFE4D0')[:3]
    o = srgb('#C65A2A')[:3]
    for z, s_, h, c in ((0.06, 0.92, 0.16, o), (0.19, 0.74, 0.12, w), (0.52, 0.52, 0.56, w), (0.84, 0.66, 0.10, o), (0.93, 0.58, 0.10, w)):
        M.box((0, 0, z), (s_, s_, h), col=c, bev=0.015)
    M.box((0, -0.262, 0.50), (0.24, 0.03, 0.34), col=(0.10, 0.035, 0.02), bev=0.004)
    M.box((0, 0, 0.97), (0.44, 0.44, 0.05), col=(0.10, 0.055, 0.03))
    for sx in (-1, 1):
        M.lathe(
            [(0.001, 0), (0.035, 0.0), (0.055, 0.03), (0.04, 0.032), (0.001, 0.015)], 10, TRS((sx * 0.24, -0.24, 0.985)), srgb('#A5522E')
        )
    b = bush('tulsi_p', (0.30, 0.30, 0.42), 900, (0.055, 0.032), ('#5E8F35', '#86AA4A', '#46702A'), seed=8)
    place(b, (0, 0, 0.98))
    return [M.obj('tulsi_b', m_paint_v()), b]


def hoop(r=0.27):
    """child's rolling hoop"""
    M = MB()
    a = np.linspace(0, 6.283, 33)
    M.tube(np.stack([np.cos(a) * r, np.zeros(33), r + np.sin(a) * r], 1), 0.017, 6, (0.02, 0.02, 0.02), False)
    return [M.obj('hoop', m_vcol('bike', 0.35, 0.5, 0.05))]

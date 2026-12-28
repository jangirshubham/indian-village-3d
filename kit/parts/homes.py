"""Houses and their details: thatch, clay tiles, doors, garlands, washing, a temple."""

from toolkit import *
from materials import *

# --------------------------------------------------------------------
# thatch
# --------------------------------------------------------------------
STRAW = np.array([srgb(h)[:3] for h in ('#D8B36A', '#C79F5C', '#B08A55', '#E3C583', '#9C7C52', '#CFAF7A')], np.float32)


def strands(P0, T, S, N, L, W, lift, droop, tone=None, seg=3):
    """many flat straws: start P0, direction T, side S, normal N"""
    n = len(P0)
    u = np.linspace(0, 1, seg + 1)[None, :, None]
    C = P0[:, None] + T[:, None] * (u * L[:, None, None]) + N[:, None] * (lift[:, None, None] * u**1.5)
    C = C + np.array([0, 0, -1], np.float32) * (droop[:, None, None] * u**2)
    w = (W[:, None, None] * (1 - 0.55 * u)) / 2
    V = np.stack([C - S[:, None] * w, C + S[:, None] * w], 2)  # n,seg+1,2,3
    V = V.reshape(-1, 3)
    k = (seg + 1) * 2
    b = np.arange(n)[:, None] * k
    i = np.arange(seg)[None] * 2
    q = np.stack([b + i, b + i + 1, b + i + 3, b + i + 2], -1).reshape(-1, 4)
    col = STRAW[R.integers(0, len(STRAW), n)] * R.uniform(0.75, 1.15, (n, 1))
    if tone is not None:
        col = col * tone[:, None]
    shade = (0.55 + 0.5 * np.linspace(0, 1, seg + 1))[None, :, None, None]
    cc = np.broadcast_to(col[:, None, None, :] * shade, (n, seg + 1, 2, 3)).reshape(-1, 3)
    return V.astype(np.float32), q, cc


def thatch(name, W, D, z0, rise, dens=420, thick=0.24, cy=0.0, courses=6, seed=1, tone=1.0, ridge=True, gable=False):
    """hipped thatched roof over a W x D footprint, eaves at z0"""
    a, b = W / 2, D / 2
    sl = rise / b

    def dist(x, y):
        dx = (a - np.abs(x)) * (1.25 if not gable else 9)
        dy = b - np.abs(y)
        k = 0.55
        h = np.maximum(k - np.abs(dx - dy), 0) / k
        return np.minimum(dx, dy) - h * h * k * 0.25

    def H(x, y):
        d = dist(x, y)
        z = sl * d
        top = rise - 0.12
        k = 0.35
        h = np.maximum(k - np.abs(z - top), 0) / k
        z = np.minimum(z, top + 0.12) - h * h * k * 0.25
        wob = (fbm(np.stack([x * 0.7 + seed, y * 0.7], -1), 3, seed) - 0.5) * 0.22
        return z0 + z + wob * smoothstep(0, 0.6, d) - 0.05 * np.cos(np.clip(x / a, -1, 1) * np.pi) * smoothstep(0, b, d)

    e = 0.02

    def grad(x, y):
        return (H(x + e, y) - H(x - e, y)) / (2 * e), (H(x, y + e) - H(x, y - e)) / (2 * e)

    obs = []
    # solid core
    nx, ny = int(W / 0.09), int(D / 0.09)
    X, Y = np.meshgrid(np.linspace(-a, a, nx), np.linspace(-b, b, ny), indexing='ij')
    Z = H(X, Y) - 0.03
    mb = MB()
    core = srgb('#8A6A40')
    mb.sheet(np.stack([X, Y + cy, Z], -1), core)
    ex = np.concatenate([X[:, 0], X[-1, 1:], X[::-1, -1][1:], X[0, ::-1][1:]])
    ey = np.concatenate([Y[:, 0], Y[-1, 1:], Y[::-1, -1][1:], Y[0, ::-1][1:]])
    ez = H(ex, ey) - 0.03
    ins = 1 - 0.10
    skirt = np.stack(
        [
            np.stack([ex, ey + cy, ez], -1),
            np.stack([ex * (1 - 0.015), ey * (1 - 0.02) + cy, ez - thick], -1),
            np.stack([ex * ins, ey * ins + cy, ez - thick + 0.02], -1),
            np.stack([ex * 0.4, ey * 0.4 + cy, ez - thick + rise * 0.45], -1),
        ],
        1,
    )
    mb.sheet(skirt, srgb('#6B5030'))
    obs.append(mb.obj(name + '_core', m_mud()))
    # courses of straw
    area = W * D * math.sqrt(1 + sl * sl)
    n = int(area * dens)
    x = R.uniform(-a, a, n)
    y = R.uniform(-b, b, n)
    d = dist(x, y)
    gx, gy = grad(x, y)
    gl = np.sqrt(gx * gx + gy * gy) + 1e-6
    ux, uy = -gx / gl, -gy / gl  # horizontal down-slope dir
    delta = b / courses
    c = np.floor(np.clip(d, 0, b - 1e-3) / delta)
    frac = d / delta - c
    end_d = c * delta - R.normal(0, 0.035, n) - 0.02  # where the straw ends
    Lh = delta * R.uniform(1.0, 1.7, n)
    sd = d - end_d  # horizontal travel to the end
    ex_, ey_ = x + ux * sd, y + uy * sd
    sx, sy = ex_ - ux * Lh, ey_ - uy * Lh
    P0 = np.stack([sx, sy, H(np.clip(sx, -a, a), np.clip(sy, -b, b))], -1)
    P1 = np.stack([ex_, ey_, H(np.clip(ex_, -a, a), np.clip(ey_, -b, b)) - np.maximum(-end_d, 0) * sl], -1)
    T = P1 - P0
    L = np.linalg.norm(T, axis=1)
    T = norm(T)
    up = np.array([0, 0, 1.0])
    S = norm(np.cross(T, up))
    N = norm(np.cross(S, T))
    T = norm(T + S * R.normal(0, 0.09, (n, 1)))
    S = norm(np.cross(T, N))
    lay = R.uniform(0, 1, n)
    P0 = P0 + N * (0.0 + 0.035 * lay[:, None])
    P0[:, 1] += cy
    tn = tone * (0.8 + 0.35 * fbm(np.stack([x * 1.1, y * 1.1], -1), 3, seed + 5)) * (0.72 + 0.4 * lay)
    V, q, cc = strands(
        P0, T, S, N, L, R.uniform(0.010, 0.020, n), R.uniform(0.02, 0.075, n), np.where(c == 0, R.uniform(0.0, 0.12, n), 0.0), tn
    )
    M = MB()
    M.add(V, q, None, cc)
    # shaggy eave
    per = 2 * (W + D)
    m = int(per * 330)
    s_ = R.uniform(0, per, m)

    def rim(s):
        s = np.mod(s, per)
        px = np.empty_like(s)
        py = np.empty_like(s)
        ox = np.zeros_like(s)
        oy = np.zeros_like(s)
        k = s < W
        px[k] = -a + s[k]
        py[k] = -b
        oy[k] = -1
        k2 = (s >= W) & (s < W + D)
        px[k2] = a
        py[k2] = -b + s[k2] - W
        ox[k2] = 1
        k3 = (s >= W + D) & (s < 2 * W + D)
        px[k3] = a - (s[k3] - W - D)
        py[k3] = b
        oy[k3] = 1
        k4 = s >= 2 * W + D
        px[k4] = -a
        py[k4] = b - (s[k4] - 2 * W - D)
        ox[k4] = -1
        return px, py, ox, oy

    px, py, ox, oy = rim(s_)
    t = R.uniform(0, 1, m)
    z = H(np.clip(px, -a, a), np.clip(py, -b, b)) - 0.02 - t * thick
    out = np.stack([ox, oy, np.zeros(m)], -1)
    inn = R.uniform(0.10, 0.22, m)
    P0 = np.stack([px, py, z], -1) - out * inn[:, None]
    P0[:, 1] += cy
    T = norm(out + np.stack([R.normal(0, 0.12, m), R.normal(0, 0.12, m), -R.uniform(0.25, 0.95, m)], -1))
    S = norm(np.cross(T, up))
    N = norm(np.cross(S, T))
    V, q, cc = strands(
        P0,
        T,
        S,
        N,
        inn + R.uniform(0.04, 0.20, m),
        R.uniform(0.010, 0.020, m),
        np.zeros(m),
        R.uniform(0, 0.08, m),
        tone * (1.05 - 0.45 * t),
    )
    M.add(V, q, None, cc)
    # ridge roll
    if ridge:
        rl = a - b / (1.25 if not gable else 9) + 0.12
        m = int(rl * 2 * 900)
        x = R.uniform(-rl, rl, m)
        sg = np.where(R.uniform(0, 1, m) < 0.5, -1, 1)
        z = H(x, np.zeros(m)) + 0.07
        P0 = np.stack([x, cy + R.normal(0, 0.03, m), z + R.uniform(0, 0.05, m)], -1)
        T = norm(np.stack([R.normal(0, 0.16, m), sg * 1.0, np.full(m, -0.42) - R.uniform(0, 0.4, m)], -1))
        S = norm(np.cross(T, up))
        N = norm(np.cross(S, T))
        V, q, cc = strands(
            P0,
            T,
            S,
            N,
            R.uniform(0.35, 0.62, m),
            R.uniform(0.010, 0.020, m),
            R.uniform(0.02, 0.05, m),
            R.uniform(0.05, 0.15, m),
            np.full(m, tone * 1.02),
        )
        M.add(V, q, None, cc)
        # bamboo poles holding the ridge
        P = MB()
        bc = (1, 1, 1)
        for sy in (-1, 1):
            xs = np.linspace(-rl - 0.1, rl + 0.1, 9)
            ys = np.full(9, sy * 0.42)
            P.tube(np.stack([xs, ys + cy, H(xs, ys) + 0.13], -1), 0.028, 7, bc)
        k = max(3, int(rl * 2 / 0.75))
        for x0 in np.linspace(-rl, rl, k):
            for sy in (-1, 1):
                yy = np.array([-0.18 * sy, 0.1 * sy, 0.4 * sy, 0.75 * sy])
                xx = x0 + np.array([-0.12, 0, 0.1, 0.22]) * sy
                zz = H(xx, yy) + 0.12
                zz[0] += 0.16
                P.tube(np.stack([xx, yy + cy, zz], -1), 0.022, 6, bc)
        obs.append(P.obj(name + '_poles', m_wood('bamboo', '#8F6F3F', '#C7A565')))
    obs.append(M.obj(name + '_straw', m_straw(), smooth=False))
    return obs, H


# --------------------------------------------------------------------
# small parts
# --------------------------------------------------------------------


def door_leaf(mb, w, h, col, x0, y, z0, ang=0.0, side=1):
    """plank door leaf hinged at x0; opens inwards by ang"""
    M = MB()
    n = 4
    for i in range(n):
        M.box(((i + 0.5) * w / n * side, 0, h / 2), (w / n - 0.008, 0.035, h), col=col, bev=0.006)
    for z in (0.18, 0.5, 0.82):
        M.box((w / 2 * side, -0.028, h * z), (w * 0.96, 0.03, 0.09), col=np.array(col) * 0.8, bev=0.006)
    for z in (0.18, 0.5, 0.82):
        for i in range(n):
            M.lathe(
                [(0, 0), (0.014, 0), (0.010, 0.012), (0, 0.016)],
                6,
                TRS(((i + 0.5) * w / n * side, -0.043, h * z), (math.pi / 2, 0, 0)),
                col=(0.25, 0.22, 0.18),
            )
    M.xform(TRS((x0, y, z0), (0, 0, ang)))
    for v, c in zip(M.v, M.c):
        pass
    base = mb.n
    mb.v += M.v
    mb.c += M.c
    mb.q += [q + base for q in M.q]
    mb.t += [t + base for t in M.t]
    mb.n += M.n


def garland(name, a, b, sag, n, r=0.032, drops=0, dl=0.35):
    """marigold garland (toran) with mango leaves"""
    a = np.array(a, float)
    b = np.array(b, float)
    B = MB()
    L = MB()
    cols = [srgb('#F08A12'), srgb('#F6B31B'), srgb('#E9680C')]

    def ball(p, c, r):
        pr = [(0.001, -r), (0.6 * r, -0.8 * r), (r, -0.2 * r), (0.95 * r, 0.35 * r), (0.5 * r, 0.85 * r), (0.001, r)]
        B.lathe(pr, 8, TRS(tuple(p), (R.uniform(0, 3), R.uniform(0, 3), 0)), col=np.array(c[:3]) * R.uniform(0.8, 1.2))

    for i in range(n):
        t = i / (n - 1)
        p = a + (b - a) * t
        p[2] -= sag * 4 * t * (1 - t)
        ball(p, cols[i % 3 if i % 5 else 0], r * R.uniform(0.9, 1.1))
        if i % 2 == 0:
            l = R.uniform(0.11, 0.15)
            w = 0.022
            dx = R.uniform(-0.03, 0.03)
            y = -R.uniform(0.0, 0.02)
            pts = (
                np.array([[0, 0, 0], [-w, y, -l * 0.4], [0, y - 0.008, -l * 0.45], [w, y, -l * 0.4], [dx, y, -l]])
                + p
                + np.array([0, -0.01, -r * 0.6])
            )
            L.add(pts, None, [[0, 1, 2], [0, 2, 3], [1, 4, 2], [2, 4, 3]], np.array(srgb('#4F8A2C')[:3]) * R.uniform(0.7, 1.3))
    for k in range(drops):
        t = (k + 0.5) / drops if drops > 1 else 0.5
        for e in ((0, a), (1, b)):
            if k:
                break
            for i in range(int(dl / (r * 1.7))):
                ball(e[1] + np.array([0, 0, -(i + 1) * r * 1.7]), cols[(i // 2) % 2], r * 0.95)
    return [B.obj(name + '_f', m_vcol('petal', 0.7, 0.2, 0.25, 0.4, 60)), L.obj(name + '_l', m_leaf('leaf_t', 0.3))]


def pot(kind='matka', col='#B5613A', s=1.0):
    """kind 'matka' (round water pot), 'kalash' (brass pot), 'bowl' or 'bucket'. Returns an MB: pot('bowl').obj('bowl1', m_vcol())"""
    pr = {
        'matka': [
            (0.001, 0),
            (0.10, 0.005),
            (0.19, 0.07),
            (0.225, 0.17),
            (0.205, 0.27),
            (0.14, 0.335),
            (0.095, 0.36),
            (0.09, 0.385),
            (0.125, 0.41),
            (0.128, 0.42),
            (0.105, 0.418),
            (0.08, 0.39),
            (0.07, 0.34),
            (0.001, 0.30),
        ],
        'kalash': [
            (0.001, 0),
            (0.07, 0),
            (0.075, 0.015),
            (0.13, 0.06),
            (0.155, 0.13),
            (0.14, 0.20),
            (0.085, 0.245),
            (0.062, 0.27),
            (0.062, 0.29),
            (0.105, 0.325),
            (0.108, 0.335),
            (0.085, 0.33),
            (0.05, 0.29),
            (0.001, 0.27),
        ],
        'bowl': [(0.001, 0), (0.07, 0.0), (0.13, 0.05), (0.165, 0.12), (0.17, 0.13), (0.155, 0.125), (0.11, 0.06), (0.001, 0.03)],
        'bucket': [
            (0.001, 0),
            (0.10, 0),
            (0.105, 0.01),
            (0.14, 0.26),
            (0.15, 0.265),
            (0.148, 0.275),
            (0.135, 0.27),
            (0.10, 0.03),
            (0.001, 0.02),
        ],
    }[kind]
    from scipy.interpolate import PchipInterpolator

    pr = np.array(pr)
    tt = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))])
    q = np.sort(np.concatenate([np.linspace(0, tt[-1], 44), tt]))
    pr = np.maximum(PchipInterpolator(tt, pr)(q), 0)
    m = MB()
    m.lathe(pr * s, 36, col=srgb(col))
    if kind == 'matka':
        for z, r in ((0.205, 0.2235), (0.235, 0.218)):
            m.lathe(np.array([(r + 0.001, z - 0.007), (r + 0.004, z), (r + 0.001, z + 0.007)]) * s, 28, col=srgb('#F0DFC4'))
    return m


def cloth_panel(mb, a, b, h, col, border, seed=0, wind=0.10, nx=22, nz=16):
    """washing that hangs from a to b, h long, added to mb"""
    a = np.array(a, float)
    b = np.array(b, float)
    u = np.linspace(0, 1, nx)
    v = np.linspace(0, 1, nz)
    U, V = np.meshgrid(u, v, indexing='ij')
    P = a + (b - a) * U[..., None]
    P[..., 2] -= 0.05 * 4 * U * (1 - U) + V * h
    side = np.cross(b - a, (0, 0, 1))
    side /= np.linalg.norm(side)
    w = (np.sin(U * 13 + seed) * 0.035 + np.sin(U * 5 + V * 2.5 + seed * 2) * wind) * (0.25 + V) + wind * 1.3 * V**1.5
    P = P + side * w[..., None]
    c = np.tile(np.array(col[:3]), (nx, nz, 1))
    m = (V > 0.86) | (V < 0.04)
    c[m] = border[:3]
    m2 = (V > 0.74) & (V < 0.79)
    c[m2] = border[:3]
    mb.sheet(P, c)


# --------------------------------------------------------------------
# painted mud hut
# --------------------------------------------------------------------


def mud_hut(art=None):
    """painted mud hut with a thatched roof; `art` is a black and white picture painted on the front wall"""
    W, D, HT = 6.0, 4.2, 2.80
    ph = 0.42
    obs = []
    dx, dw, dh = -0.35, 1.0, 1.85
    wx, wz, ww, wh = 1.62, 1.18, 0.78, 0.78
    mud = srgb('#B4733F')
    geru = srgb('#7A3320')
    s = SDF()
    s.box((0, 0, HT / 2), (W / 2, D / 2, HT / 2 + 0.15), 0.10, mud, 0)
    s.box((dx, -D / 2, dh / 2 - 0.3), (dw / 2, 0.95, dh / 2 + 0.3), 0.03, mud, 0.05, op='s')
    s.box((wx, -D / 2, wz), (ww / 2, 0.30, wh / 2), 0.03, mud, 0.05, op='s')
    s.box((W / 2, 0.1, 1.45), (0.28, 0.30, 0.30), 0.03, mud, 0.05, op='s')
    disp = lambda P: (fbm(P * 1.3, 3, 4) - 0.5) * 0.07 + (fbm(P * 6, 2, 9) - 0.5) * 0.016 - 0.05 * np.clip(1 - P[:, 2] / 1.2, 0, 1) ** 2

    def paint(v, c):
        edge = v[:, 2] + (fbm(v * 5, 2, 3) - 0.5) * 0.05
        m = (edge < 0.52) & (np.abs(v[:, 1]) > D / 2 - 0.22) | (edge < 0.52) & (np.abs(v[:, 0]) > W / 2 - 0.22)
        c[m] = geru[:3]
        ins = (np.abs(v[:, 0]) < W / 2 - 0.25) & (np.abs(v[:, 1]) < D / 2 - 0.25)
        c[ins] = np.array(mud[:3]) * 0.12
        return c

    walls = s.obj('A_walls', 0.03, m_art(art, W, 2.35, -W / 2, 0.0) if art else m_mud(), disp, paint)
    place(walls, (0, 0, ph))
    obs.append(walls)
    # plinth + steps
    p = SDF()
    pc = srgb('#A3714A')
    p.box((0, -0.75, ph / 2 - 0.1), (3.75, 3.05, ph / 2 + 0.1), 0.09, pc, 0)
    p.box((dx, -4.02, 0.10), (0.80, 0.36, 0.17), 0.06, pc, 0.06)
    P2 = lambda P: (fbm(P * 1.6, 3, 14) - 0.5) * 0.07 + (fbm(P * 7, 2, 19) - 0.5) * 0.014

    def ppaint(v, c):
        front = (v[:, 2] < ph - 0.05) & (v[:, 2] > ph - 0.15) & (v[:, 1] > -3.84)
        c[front] = srgb('#E9D9BF')[:3]
        return c

    obs.append(p.obj('A_plinth', 0.03, m_mud(), P2, ppaint))
    # door
    teal = srgb('#2C8C8C')[:3]
    fy = -D / 2 + 0.03
    F = MB()
    fc = srgb('#1F6E78')[:3]
    for sx in (-1, 1):
        F.box((dx + sx * (dw / 2 - 0.03), fy, ph + dh / 2), (0.10, 0.16, dh + 0.04), col=fc, bev=0.012)
    F.box((dx, fy, ph + dh - 0.01), (dw + 0.1, 0.18, 0.11), col=fc, bev=0.012)
    F.box((dx, fy, ph + 0.03), (dw, 0.16, 0.07), col=fc, bev=0.012)
    door_leaf(F, dw / 2 - 0.07, dh - 0.10, teal, dx - dw / 2 + 0.06, fy + 0.02, ph + 0.05, 0.0, 1)
    door_leaf(F, dw / 2 - 0.07, dh - 0.10, teal, dx + dw / 2 - 0.06, fy + 0.02, ph + 0.05, -1.15, -1)
    # window
    for sx in (-1, 1):
        F.box((wx + sx * (ww / 2 - 0.02), fy, ph + wz), (0.07, 0.12, wh + 0.02), col=fc, bev=0.01)
    for sz in (-1, 1):
        F.box((wx, fy, ph + wz + sz * (wh / 2 - 0.02)), (ww + 0.06, 0.12, 0.07), col=fc, bev=0.01)
    for i in range(5):
        F.tube(
            [(wx - ww / 2 + (i + 1) * ww / 6, fy + 0.01, ph + wz - wh / 2), (wx - ww / 2 + (i + 1) * ww / 6, fy + 0.01, ph + wz + wh / 2)],
            0.014,
            6,
            (0.12, 0.10, 0.08),
        )
    F.box((wx, fy + 0.01, ph + wz), (ww, 0.02, 0.03), col=(0.12, 0.10, 0.08))
    obs.append(F.obj('A_door', m_paint_v()))
    K = MB()
    K.box((dx, -D / 2 + 0.85, ph + dh / 2), (dw + 0.3, 0.05, dh + 0.3), col=(0.01, 0.008, 0.006))
    K.box((wx, -D / 2 + 0.26, ph + wz), (ww + 0.1, 0.03, wh + 0.1), col=(0.012, 0.01, 0.008))
    obs.append(K.obj('A_dark', m_flat('dark', '#120D0A')))
    obs += garland(
        'A_toran', (dx - dw / 2 - 0.06, fy - 0.13, ph + dh + 0.04), (dx + dw / 2 + 0.06, fy - 0.13, ph + dh + 0.04), 0.13, 31, 0.034, 1, 0.5
    )
    # roof
    th, H = thatch('A_roof', W + 1.4, D + 1.35, ph + HT - 0.30, 2.30, dens=430, cy=-0.02)
    obs += th
    # rafters peeping out
    Q = MB()
    for x in np.linspace(-3.3, 3.3, 12):
        for sy in (-1, 1):
            Q.tube([(x, sy * (D / 2 - 0.1), ph + HT - 0.06), (x, sy * (D / 2 + 0.55), ph + HT - 0.50)], 0.035, 7, (1, 1, 1))
    obs.append(Q.obj('A_rafters', m_wood()))
    return obs


# --------------------------------------------------------------------
# tiled house with a verandah
# --------------------------------------------------------------------


def tile_slope(mb, p_ridge0, p_ridge1, p_eave0, p_eave1, sp=0.215, ex=0.30, r=0.105, seed=0):
    """country half-round tiles on a planar slope: ridge line -> eave line"""
    a0, a1, b0, b1 = [np.array(p, float) for p in (p_ridge0, p_ridge1, p_eave0, p_eave1)]
    along = a1 - a0
    W = np.linalg.norm(along)
    X = along / W
    dn = b0 - a0
    L = np.linalg.norm(dn)
    Y = dn / L
    Nn = np.cross(Y, X)
    if Nn[2] < 0:
        Nn = -Nn
    nc = int(W / sp)
    nr = int(L / ex) + 1
    g = np.random.default_rng(seed)
    cols = np.array([srgb(h)[:3] for h in ('#B45B38', '#A44F33', '#C06A42', '#8F4A34', '#BC6A48', '#9A5A40')])
    th = np.linspace(0, np.pi, 7)

    def one(cx, y0, up, rr, ln, lift):
        j = g.normal(0, 0.012)
        tl = g.normal(0, 0.015)
        c = cols[g.integers(len(cols))] * g.uniform(0.75, 1.15)
        if g.uniform() < 0.10:
            c = c * 0.55 + np.array(srgb('#4F5236')[:3]) * 0.35
        V = []
        for yy, k, inner in ((y0, 0.88, 0), (y0 + ln, 1.0, 0), (y0 + ln, 1.0, 1)):
            q = rr * k - (0.016 if inner else 0)
            lx = np.cos(th) * q + cx + j + tl * (yy - y0) / ln
            lz = np.sin(th) * q * up + lift + (0.030 * (yy - y0) / ln if up > 0 else 0.02)
            V.append(a0 + lx[:, None] * X + yy * Y + lz[:, None] * Nn)
        V = np.concatenate(V)
        n = len(th)
        i = np.arange(n - 1)
        mb.add(
            V,
            np.concatenate([np.stack([i, i + 1, n + i + 1, n + i], 1), np.stack([n + i, n + i + 1, 2 * n + i + 1, 2 * n + i], 1)]),
            None,
            c,
        )

    for r_ in range(nr):
        y0 = L - (r_ + 1) * ex + 0.06 + g.normal(0, 0.004)
        if y0 < -ex:
            continue
        for k in range(nc + 1):
            cx = k * W / nc
            sag = 0.02 * math.sin(k * 0.7 + seed)
            one(cx, y0 + g.normal(0, 0.012), -1, r * 1.0, ex + 0.07, 0.10 + sag * 0.3)
            if k < nc:
                one(cx + W / nc / 2, y0 + g.normal(0, 0.012), 1, r * 0.98, ex + 0.07, 0.075 + sag * 0.3)


def tiled_house():
    """whitewashed house: clay-tile roof carried over a verandah"""
    W, D, HT = 7.0, 4.0, 2.7
    ph = 0.45
    vd = 1.7
    obs = []
    zr = ph + 4.35
    yr = 0.15
    fe = (-D / 2 - vd - 0.35, ph + 1.95)
    be = (D / 2 + 0.5, ph + 2.55)
    sf = (zr - fe[1]) / (yr - fe[0])
    sb = (zr - be[1]) / (be[0] - yr)
    s = SDF()
    wc = srgb('#F1E8D8')

    def wall(P):
        q = np.abs(P - np.array([0, 0, HT / 2 + 0.9], np.float32)) - np.array([W / 2, D / 2, HT / 2 + 1.1], np.float32) + 0.05
        d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - 0.05
        z = P[:, 2] + ph
        pf = (z - (zr - 0.10 - sf * (yr - P[:, 1]))) * 0.85
        pb = (z - (zr - 0.10 - sb * (P[:, 1] - yr))) * 0.8
        return np.maximum(d, np.maximum(pf, pb))

    s.fn(wall, (-W / 2, -D / 2, -0.2), (W / 2, D / 2, 4.4), wc, 0)
    doors = [(-0.2, 0.98, 1.9)]
    wins = [(-2.2, 1.25, 0.8, 0.85), (2.0, 1.25, 0.8, 0.85)]
    for x, w, h in doors:
        s.box((x, -D / 2, h / 2 - 0.3), (w / 2, 0.5, h / 2 + 0.3), 0.02, wc, 0.02, op='s')
    for x, z, w, h in wins:
        s.box((x, -D / 2, z), (w / 2, 0.2, h / 2), 0.02, wc, 0.02, op='s')
    s.box((W / 2, 0, 1.6), (0.2, 0.32, 0.36), 0.02, wc, 0.02, op='s')
    disp = lambda P: (fbm(P * 1.1, 3, 24) - 0.5) * 0.035
    w_ = s.obj('B_walls', 0.04, m_plaster('B_plaster', '#F3EADA', '#9A4327', 0.78, '#F3EADA', 0.5), disp)
    place(w_, (0, 0, ph))
    obs.append(w_)
    p = SDF()
    pc = srgb('#B08D6A')
    p.box((0, -vd / 2 - 0.1, ph / 2 - 0.1), (W / 2 + 0.3, D / 2 + vd / 2 + 0.3, ph / 2 + 0.1), 0.06, pc, 0)
    p.box((-0.2, -D / 2 - vd - 0.55, 0.08), (0.7, 0.4, 0.16), 0.05, pc, 0.03)
    obs.append(p.obj('B_plinth', 0.04, m_mud(), lambda P: (fbm(P * 1.6, 3, 31) - 0.5) * 0.05))
    F = MB()
    g1 = srgb('#3F7F55')[:3]
    g2 = srgb('#2F6343')[:3]
    fy = -D / 2 + 0.02
    for x, w, h in doors:
        for sx in (-1, 1):
            F.box((x + sx * (w / 2 - 0.03), fy, ph + h / 2), (0.10, 0.14, h + 0.04), col=g2, bev=0.01)
        F.box((x, fy, ph + h), (w + 0.1, 0.16, 0.11), col=g2, bev=0.01)
        door_leaf(F, w / 2 - 0.07, h - 0.08, g1, x - w / 2 + 0.06, fy + 0.03, ph + 0.04, 0.0, 1)
        door_leaf(F, w / 2 - 0.07, h - 0.08, g1, x + w / 2 - 0.06, fy + 0.03, ph + 0.04, 0.0, -1)
    for x, z, w, h in wins:
        for sx in (-1, 1):
            F.box((x + sx * (w / 2 - 0.02), fy, ph + z), (0.07, 0.12, h), col=g2, bev=0.01)
            F.box((x + sx * (w / 2 + 0.20), fy - 0.07, ph + z), (0.40, 0.03, h), (0, 0, sx * 0.18), g1, 0.008)
        for sz in (-1, 1):
            F.box((x, fy, ph + z + sz * (h / 2 - 0.02)), (w, 0.12, 0.07), col=g2, bev=0.01)
        for i in range(5):
            F.tube(
                [(x - w / 2 + (i + 1) * w / 6, fy, ph + z - h / 2), (x - w / 2 + (i + 1) * w / 6, fy, ph + z + h / 2)],
                0.012,
                6,
                (0.1, 0.1, 0.1),
            )
    obs.append(F.obj('B_door', m_paint_v()))
    K = MB()
    [K.box((x, -D / 2 + 0.16, ph + z), (w + 0.05, 0.03, h + 0.05), col=(0.01, 0.01, 0.01)) for x, z, w, h in wins]
    K.box((doors[0][0], -D / 2 + 0.3, ph + 1), (1.1, 0.03, 2.1))
    obs.append(K.obj('B_dark', m_flat('dark', '#120D0A')))
    Q = MB()
    wd = (1, 1, 1)
    yp = -D / 2 - vd + 0.12
    zt = zr - 0.22 - sf * (yr - yp)
    for x in np.linspace(-W / 2 + 0.1, W / 2 - 0.1, 5):
        Q.box((x, yp, ph + 0.12), (0.22, 0.22, 0.24), col=(0.8, 0.8, 0.8), bev=0.02)
        Q.box((x, yp, (ph + zt) / 2), (0.13, 0.13, zt - ph), col=wd, bev=0.02)
        Q.box((x, yp, zt - 0.16), (0.46, 0.12, 0.10), col=wd, bev=0.03)
        Q.box((x, yp, zt - 0.26), (0.28, 0.13, 0.10), col=wd, bev=0.03)
    Q.box((0, yp, zt - 0.04), (W + 0.5, 0.14, 0.16), col=wd, bev=0.015)
    for x in np.linspace(-W / 2 - 0.3, W / 2 + 0.3, 15):
        Q.beam((x, yr, zr - 0.10), (x, fe[0] + 0.05, fe[1] - 0.02), 0.07, 0.09, wd, 0.008)
        Q.beam((x, yr, zr - 0.10), (x, be[0] - 0.05, be[1] - 0.02), 0.07, 0.09, wd, 0.008)
    obs.append(Q.obj('B_wood', m_wood()))
    e = 0.55
    T = MB()
    tile_slope(T, (-W / 2 - e, yr, zr), (W / 2 + e, yr, zr), (-W / 2 - e, fe[0], fe[1]), (W / 2 + e, fe[0], fe[1]), seed=2)
    tile_slope(T, (-W / 2 - e, yr, zr), (W / 2 + e, yr, zr), (-W / 2 - e, be[0], be[1]), (W / 2 + e, be[0], be[1]), seed=5)
    rc = np.array(srgb('#A9553A')[:3])
    for x in np.arange(-W / 2 - e, W / 2 + e, 0.34):
        th = np.linspace(-0.25, np.pi + 0.25, 9)
        V = np.concatenate(
            [
                np.stack([np.full(9, x + o), yr + np.cos(th) * 0.17 * k, zr + 0.06 + np.sin(th) * 0.15 * k], 1)
                for o, k in ((0, 0.92), (0.38, 1.04))
            ]
        )
        i = np.arange(8)
        T.add(V, np.stack([i, i + 1, 9 + i + 1, 9 + i], 1), None, rc * R.uniform(0.7, 1.15))
    obs.append(T.obj('B_tiles', m_clay()))
    U = MB()
    d = 0.035
    U.add(
        [
            (-W / 2 - e, yr, zr - d),
            (W / 2 + e, yr, zr - d),
            (W / 2 + e, fe[0] + 0.1, fe[1] - d + 0.05),
            (-W / 2 - e, fe[0] + 0.1, fe[1] - d + 0.05),
            (W / 2 + e, be[0] - 0.1, be[1] - d + 0.05),
            (-W / 2 - e, be[0] - 0.1, be[1] - d + 0.05),
        ],
        [[0, 1, 2, 3], [1, 0, 5, 4]],
        None,
        srgb('#5B4632'),
    )
    obs.append(U.obj('B_under', m_flat('under', '#5B4632'), False))
    return obs


# --------------------------------------------------------------------
# flat-roofed painted house
# --------------------------------------------------------------------


def painted_house(col='#79BFC2'):
    """flat-roofed house with outside stairs, water tank, dish and solar panel"""
    W, D, HT = 5.6, 4.8, 3.15
    ph = 0.35
    obs = []
    s = SDF()
    wc = srgb(col)
    s.box((0, 0, HT / 2), (W / 2, D / 2, HT / 2 + 0.2), 0.035, wc, 0)
    s.box((0, 0, HT + 0.32), (W / 2 + 0.04, D / 2 + 0.04, 0.36), 0.03, wc, 0)
    s.box((0, 0, HT + 0.48), (W / 2 - 0.13, D / 2 - 0.13, 0.42), 0.02, wc, 0.01, op='s')
    s.box((0, 0, HT - 0.02), (W / 2 + 0.12, D / 2 + 0.12, 0.06), 0.02, wc, 0)
    dx, dw, dh = -1.0, 1.0, 2.0
    wx, wz, ww, wh = 1.25, 1.55, 1.15, 1.05
    s.box((dx, -D / 2, dh / 2 - 0.3), (dw / 2, 0.4, dh / 2 + 0.3), 0.01, wc, 0.01, op='s')
    s.box((wx, -D / 2, wz), (ww / 2, 0.2, wh / 2), 0.01, wc, 0.01, op='s')
    s.box((W / 2, 0.3, 1.6), (0.2, 0.5, 0.5), 0.01, wc, 0.01, op='s')
    w_ = s.obj(
        'C_walls', 0.035, m_plaster('C_plaster', col, '#F4EBDD', 0.55, '#C65B3C', 0.62), lambda P: (fbm(P * 1.1, 3, 44) - 0.5) * 0.015
    )
    place(w_, (0, 0, ph))
    obs.append(w_)
    B = MB()
    cem = srgb('#B9AC9A')[:3]
    wh_ = srgb('#F2E9DB')[:3]
    B.box((0, -0.5, ph / 2 - 0.1), (W + 1.0, D + 1.9, ph + 0.2), col=cem, bev=0.03)
    B.box((dx, -D / 2 - 1.75, 0.08), (1.5, 0.4, 0.2), col=cem, bev=0.03)
    B.box((dx, -D / 2 - 0.30, ph + dh + 0.22), (1.7, 0.62, 0.09), col=wh_, bev=0.015)
    B.box((wx, -D / 2 - 0.30, ph + wz + wh / 2 + 0.16), (1.75, 0.62, 0.09), col=wh_, bev=0.015)
    # outside stair on the right-hand side
    ns = 13
    for i in range(ns):
        z = ph + HT * (i + 1) / ns
        y = -D / 2 - 0.3 + i * 0.33
        B.box((W / 2 + 0.55, y, z / 2), (0.95, 0.34, z), col=np.array(cem) * (1.0 if i % 2 else 0.96), bev=0.01)
    obs.append(B.obj('C_cement', m_vcol('cement', 0.9, 0.15, 0.18, 0.35, 9)))
    F = MB()
    br = srgb('#7A4526')[:3]
    bd = srgb('#5C3420')[:3]
    fy = -D / 2 + 0.05
    for sx in (-1, 1):
        F.box((dx + sx * (dw / 2 - 0.03), fy, ph + dh / 2), (0.09, 0.12, dh), col=bd, bev=0.01)
    F.box((dx, fy, ph + dh - 0.02), (dw, 0.12, 0.09), col=bd, bev=0.01)
    door_leaf(F, dw / 2 - 0.06, dh - 0.06, br, dx - dw / 2 + 0.05, fy + 0.03, ph + 0.02, 0, 1)
    door_leaf(F, dw / 2 - 0.06, dh - 0.06, br, dx + dw / 2 - 0.05, fy + 0.03, ph + 0.02, -0.9, -1)
    for sx in (-1, 0, 1):
        F.box((wx + sx * (ww / 2 - 0.03), fy, ph + wz), (0.06, 0.10, wh), col=br, bev=0.01)
    for sz in (-1, 1):
        F.box((wx, fy, ph + wz + sz * (wh / 2 - 0.03)), (ww, 0.10, 0.06), col=br, bev=0.01)
    for i in range(8):
        F.tube(
            [(wx - ww / 2 + (i + 1) * ww / 9, fy - 0.01, ph + wz - wh / 2), (wx - ww / 2 + (i + 1) * ww / 9, fy - 0.01, ph + wz + wh / 2)],
            0.010,
            5,
            (0.6, 0.58, 0.55),
        )
    obs.append(F.obj('C_door', m_paint_v()))
    K = MB()
    K.box((wx, -D / 2 + 0.16, ph + wz), (ww + 0.05, 0.02, wh + 0.05))
    K.box((dx, -D / 2 + 0.32, ph + dh / 2), (dw + 0.1, 0.02, dh + 0.1))
    obs.append(K.obj('C_dark', m_flat('dark', '#120D0A')))
    # roof things: water tank, dish, solar panel, washing line
    zt = ph + HT + 0.04
    T = MB()
    bl = (0.012, 0.012, 0.014)
    pr = (
        [(0.001, 0), (0.52, 0), (0.54, 0.04)]
        + [(0.54 + (0.018 if i % 2 else 0), 0.10 + i * 0.075) for i in range(12)]
        + [(0.52, 1.0), (0.36, 1.16), (0.18, 1.19), (0.18, 1.25), (0.001, 1.26)]
    )
    T.lathe(pr, 28, TRS((-W / 2 + 0.95, D / 2 - 1.0, zt + 0.45)), col=bl)
    T.box((-W / 2 + 0.95, D / 2 - 1.0, zt + 0.22), (1.2, 1.2, 0.46), col=(0.35, 0.16, 0.10), bev=0.02)
    obs.append(T.obj('C_tank', m_vcol('tank', 0.45, 0.5, 0.1)))
    S = MB()
    S.box((0.9, D / 2 - 0.9, zt + 0.75), (1.65, 0.95, 0.035), (0.45, 0, 0), (0.010, 0.018, 0.055))
    obs.append(S.obj('C_solar', material('solar', lambda s_: s_.bsdf(s_.attr('Col'), 0.12, None, 0.6, 0, 0.6))))
    S2 = MB()
    for sx in (-1, 1):
        S2.tube([(0.9 + sx * 0.7, D / 2 - 0.55, zt), (0.9 + sx * 0.7, D / 2 - 0.55, zt + 0.92)], 0.02, 6, (0.55, 0.55, 0.55))
        S2.tube([(0.9 + sx * 0.7, D / 2 - 1.3, zt), (0.9 + sx * 0.7, D / 2 - 1.3, zt + 0.58)], 0.02, 6, (0.55, 0.55, 0.55))
    S2.tube([(W / 2 - 0.5, -D / 2 + 0.4, zt), (W / 2 - 0.5, -D / 2 + 0.4, zt + 1.25)], 0.022, 6, (0.5, 0.5, 0.5))
    S2.lathe(
        [(0.001, 0), (0.12, 0.012), (0.24, 0.045), (0.34, 0.10), (0.335, 0.105), (0.23, 0.055), (0.11, 0.02), (0.001, 0.01)],
        24,
        TRS((W / 2 - 0.5, -D / 2 + 0.36, zt + 1.3), (1.05, 0, 0.35)),
        (0.75, 0.74, 0.72),
    )
    S2.tube([(W / 2 - 0.5, -D / 2 + 0.36, zt + 1.28), (W / 2 - 0.4, -D / 2 + 0.05, zt + 1.55)], 0.01, 5, (0.4, 0.4, 0.4))
    obs.append(S2.obj('C_metal', m_vcol('metalv', 0.5, 0.5, 0.1)))
    return obs


# --------------------------------------------------------------------
# temple
# --------------------------------------------------------------------


def temple():
    """small white temple with a curved tower and a flag"""
    M = MB()
    w = srgb('#F4ECDF')[:3]
    o = srgb('#D9762B')[:3]
    gd = srgb('#E0A93A')[:3]
    for i in range(3):
        M.box((0, 0, 0.15 + i * 0.3), (6.4 - i * 0.5, 7.4 - i * 0.5, 0.3), col=w, bev=0.03)
    M.box((0, 1.0, 2.4), (3.3, 3.3, 3.0), col=w, bev=0.05)
    n = 22
    zt = 3.9
    for i in range(n):
        t = i / (n - 1)
        s = 3.35 * (1 - t**2.1 * 0.70) * (1.0 if i % 2 else 0.945)
        hh = 4.4 / n
        M.box((0, 1.0, zt + (i + 0.5) * hh), (s, s, hh * 0.98), col=w if i % 6 else np.array(o) * 0.9, bev=0.02)
        for k in range(4):
            a = k * math.pi / 2
            M.box(
                (math.cos(a) * s * 0.5, 1.0 + math.sin(a) * s * 0.5, zt + (i + 0.5) * hh),
                (s * 0.38 if k % 2 else 0.16, 0.16 if k % 2 else s * 0.38, hh * 0.98),
                col=w,
            )
    z = zt + 4.4
    M.lathe(
        [(0.001, 0), (0.45, 0), (0.80, 0.14), (0.86, 0.28), (0.80, 0.42), (0.45, 0.52), (0.001, 0.52)],
        28,
        TRS((0, 1, z)),
        w,
        ripple=lambda zz, a: 1 + 0.06 * np.cos(a * 14),
    )
    M.lathe(
        [(0.001, 0), (0.18, 0), (0.34, 0.18), (0.30, 0.36), (0.12, 0.46), (0.16, 0.54), (0.05, 0.66), (0.001, 0.92)],
        16,
        TRS((0, 1, z + 0.5)),
        gd,
    )
    for sx in (-1, 1):
        for y in (-1.0, -2.6):
            M.box((sx * 1.25, y, 2.2), (0.32, 0.32, 2.6), col=w, bev=0.04)
    M.box((0, -1.75, 3.6), (3.4, 2.6, 0.28), col=w, bev=0.04)
    M.lathe([(1.35, 0), (1.32, 0.3), (1.05, 0.75), (0.6, 1.05), (0.12, 1.2), (0.001, 1.2)], 24, TRS((0, -1.75, 3.72)), w)
    M.lathe([(0.001, 0), (0.10, 0), (0.16, 0.12), (0.05, 0.26), (0.001, 0.42)], 10, TRS((0, -1.75, 4.9)), gd)
    M.box((0, -0.62, 1.95), (1.15, 0.06, 2.1), col=(0.03, 0.02, 0.018))
    M.box((0, -0.60, 3.12), (1.5, 0.10, 0.16), col=o, bev=0.02)
    for i in range(4):
        M.box((0, -3.9 - i * 0.3, 0.75 - i * 0.2), (2.2, 0.32, 0.18), col=w, bev=0.02)
    M.tube([(0.55, 1, z - 0.5), (0.55, 1, z + 3.0)], 0.035, 6, (0.35, 0.25, 0.15))
    F = MB()
    u = np.linspace(0, 1, 12)
    G = np.stack(
        [
            np.stack([0.55 + u * 1.7, 1 + 0.12 * np.sin(u * 7) * u, z + 2.95 - 0.55 * u * 0.5 - q * (1 - u) * 0.95 - 0.15 * u], 1)
            for q in np.linspace(0, 1, 5)
        ],
        1,
    )
    F.sheet(G, srgb('#F0641A'))
    return [M.obj('temple', m_vcol('tmpl', 0.8, 0.2, 0.08, 0.2, 5), False), F.obj('temple_flag', m_cloth())]

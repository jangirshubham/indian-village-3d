"""People and animals, modelled from melted-together blobs. People face -y, animals face +x."""

from toolkit import *
from materials import *
from homes import pot

SK1 = srgb('#A8704A')
SK2 = srgb('#8F5C3C')
SK3 = srgb('#BA8159')
BLK = srgb('#17110E')
GOLD = srgb('#D9A02B')


def fig_mat():
    """skin and cloth in the figure's own colours"""
    return m_vcol('figure', 0.78, 0.2, 0.10, 0.25, 38)


# --------------------------------------------------------------------
# people
# --------------------------------------------------------------------


def _revolve(rx, ry, z0, z1, rip=0.0, n=14, seed=0.0, cx=None, cy=None):
    """cloth-like elliptical tube: rx,ry functions of t=0(bottom)..1(top)"""

    def f(P):
        z = P[:, 2]
        t = np.clip((z - z0) / (z1 - z0), 0, 1)
        a = rx(t)
        b = ry(t)
        x = P[:, 0] - (cx(t) if cx else 0)
        y = P[:, 1] - (cy(t) if cy else 0)
        ang = np.arctan2(y / b, x / a)
        q = np.hypot(x / a, y / b)
        if rip:
            q = q / (1 + rip * (1 - 0.75 * t) * np.sin(ang * n + z * 3 + 1.6 * np.sin(ang * 3 + seed) + seed))
        d = (q - 1) * np.minimum(a, b) * 0.85
        return np.maximum(d, np.maximum(z0 - z, z - z1))

    return f


def arm(s, sh, el, ha, sleeve, skin, k=0.025, r=(0.050, 0.040, 0.030, 0.026), full=False, bangle=False):
    """shoulder, elbow, hand, with a sleeve and bangles"""
    sh, el, ha = [np.array(p, float) for p in (sh, el, ha)]
    s.cap(sh, el, r[0], r[1], sleeve, k)
    if full:
        w = el + (ha - el) * 0.86
        s.cap(el, w, r[1], r[2] * 1.15, sleeve, 0.02)
        s.cap(w, ha, r[3], r[3], skin, 0.008)
    else:
        s.cap(el, ha, r[2] * 1.02, r[3], skin, 0.012)
    if bangle:
        for q in (0.70, 0.78):
            p = el + (ha - el) * q
            d = (ha - el) / np.linalg.norm(ha - el) * 0.008
            s.cap(p - d, p + d, 0.034, 0.034, GOLD, 0)
    s.ell(ha + (ha - el) / np.linalg.norm(ha - el) * 0.035, (0.032, 0.032, 0.042), skin, 0.015)


def woman(name, sari, border, blouse, pose='pot', skin=SK1, seed=0.0, pots=1, pot_cols=('#B5613A', '#D8A23A')):
    """woman in a sari. pose: 'pot' (pots on her head), 'hip' (pot on the hip) or 'well' (pulling a rope)"""
    s = SDF()
    sari = srgb(sari)
    border = srgb(border)
    blouse = srgb(blouse)
    st = 0.0 if pose == 'well' else 1.0  # stride
    # head covering first so the face can be opened
    s.ell((0, 0.025, 1.565), (0.100, 0.118, 0.128), sari, 0)
    s.ell((0, -0.120, 1.545), (0.078, 0.115, 0.118), sari, 0.018, op='s')
    s.ell((0, -0.012, 1.548), (0.074, 0.088, 0.108), skin, 0.0)
    s.cap((0, 0, 1.36), (0, -0.005, 1.47), 0.046, 0.042, skin, 0.02)
    s.ell((0, 0.006, 1.584), (0.0835, 0.0925, 0.092), BLK, 0)
    [s.ell((sx * 0.028, -0.093, 1.560), (0.0105, 0.010, 0.0085), BLK, 0) for sx in (-1, 1)]
    s.ell((0, -0.0955, 1.583), (0.0085, 0.006, 0.0085), srgb('#C21A20'), 0)
    s.ell((0, -0.088, 1.522), (0.020, 0.012, 0.0065), srgb('#8E3B34'), 0)
    s.ell((0, -0.099, 1.535), (0.010, 0.014, 0.018), skin, 0.01)
    s.cap((0, 0.10, 1.50), (0, 0.12, 1.30), 0.085, 0.12, sari, 0.06, flat=(1.15, 0.62, 1))
    s.cap((0, 0.115, 1.32), (0.03, 0.13, 0.98), 0.135, 0.125, sari, 0.05, flat=(1.15, 0.45, 1))
    s.cap((0.07, 0.135, 1.0), (0.09, 0.15, 0.62), 0.10, 0.085, sari, 0.03, flat=(1, 0.32, 1))
    # torso
    s.ell((0, 0, 1.17), (0.150, 0.100, 0.20), blouse, 0.03)
    s.cap((-0.135, 0, 1.345), (0.135, 0, 1.345), 0.056, 0.056, blouse, 0.05)
    s.cap((-0.055, -0.065, 1.215), (0.055, -0.065, 1.215), 0.062, 0.062, blouse, 0.04)
    s.ell((0, 0, 1.02), (0.132, 0.092, 0.09), skin, 0.02)
    s.chain(
        [(-0.135, -0.045, 1.385), (-0.05, -0.115, 1.27), (0.06, -0.115, 1.12), (0.135, -0.055, 0.99)],
        [0.055, 0.068, 0.072, 0.062],
        sari,
        0.02,
        flat=(1, 0.62, 1),
    )
    # skirt with pleats
    hem = 0.045
    s.fn(
        _revolve(
            lambda t: 0.205 - 0.070 * t**0.9 + 0.030 * np.exp(-(((t - 0.84) / 0.13) ** 2)),
            lambda t: (0.17 + 0.085 * st) - (0.075 + 0.085 * st) * t**0.8 + 0.028 * np.exp(-(((t - 0.84) / 0.13) ** 2)),
            hem,
            1.0,
            0.055,
            13,
            seed,
            cy=lambda t: -0.015 * st * (1 - t),
        ),
        (-0.26, -0.30, hem),
        (0.26, 0.30, 1.0),
        sari,
        0.02,
    )
    s.ell((0.065, -0.17 * st - 0.10 * (1 - st), 0.035), (0.040, 0.095, 0.034), skin, 0.0)
    s.ell((-0.065, 0.10 * st - 0.10 * (1 - st), 0.035), (0.040, 0.095, 0.034), skin, 0)
    obs = []
    P = MB()
    if pose == 'pot':
        arm(s, (0.160, 0, 1.345), (0.315, 0.01, 1.50), (0.195, -0.02, 1.735), blouse, skin, bangle=True)
        arm(s, (-0.160, 0, 1.345), (-0.245, 0.07, 1.11), (-0.235, -0.07, 0.90), blouse, skin, bangle=True)
    elif pose == 'well':
        arm(s, (0.155, -0.02, 1.345), (0.215, -0.20, 1.22), (0.05, -0.40, 1.36), blouse, skin, bangle=True)
        arm(s, (-0.155, -0.02, 1.345), (-0.215, -0.20, 1.30), (-0.03, -0.40, 1.56), blouse, skin, bangle=True)
    elif pose == 'hip':
        arm(s, (0.160, 0, 1.345), (0.33, 0.02, 1.12), (0.27, -0.13, 0.97), blouse, skin, bangle=True)
        arm(s, (-0.160, 0, 1.345), (-0.245, 0.05, 1.10), (-0.24, -0.09, 0.90), blouse, skin, bangle=True)

    def paint(v, c):
        t = v[:, 2]
        blk = np.abs(c - np.array(BLK[:3])).sum(1) < 1e-4
        m = blk & (v[:, 1] < -0.03) & (t < 1.605 - 0.55 * np.abs(v[:, 0])) & (np.hypot(np.abs(v[:, 0]) - 0.028, t - 1.560) > 0.0125)
        c[m] = skin[:3]
        m = (t > 0.055) & (t < 0.125) & (np.hypot(v[:, 0], v[:, 1]) > 0.10) & (np.abs(c - np.array(sari[:3])).sum(1) < 1e-3)
        c[m] = border[:3]
        q_ = np.linalg.norm((v - np.array([0, -0.120, 1.545])) / np.array([0.078, 0.115, 0.118]), axis=1)
        m = (np.abs(c - np.array(sari[:3])).sum(1) < 1e-3) & (t > 1.40) & (q_ < 1.19)
        c[m] = border[:3]
        m = (np.abs(c - np.array(sari[:3])).sum(1) < 1e-3) & (t > 0.56) & (t < 0.64) & (v[:, 1] > 0.10)
        c[m] = border[:3]
        return c

    obs.append(s.obj(name, 0.0115, fig_mat(), None, paint))
    if pose == 'pot':
        z = 1.695
        P.lathe([(0.05, -0.012), (0.085, -0.02), (0.10, 0), (0.085, 0.022), (0.05, 0.012)], 16, TRS((0, 0.01, z - 0.005)), srgb('#C23B3B'))
        for i in range(pots):
            k = 0.86 if i == 0 else 0.62
            m = pot('matka' if i == 0 else 'kalash', pot_cols[i], k if i == 0 else 0.8)
            m.xform(TRS((0, 0.01, z)))
            base = P.n
            P.v += m.v
            P.c += m.c
            P.q += [q + base for q in m.q]
            P.n += m.n
            z += 0.415 * k - 0.01
        obs.append(P.obj(name + '_pot', m_vcol('potv', 0.6, 0.35, 0.14, 0.15, 20)))
    if pose == 'hip':
        m = pot('kalash', pot_cols[1], 1.0)
        m.xform(TRS((0.30, -0.04, 0.98), (0, 0.12, 0)))
        obs.append(m.obj(name + '_pot', m_metal('brass', '#D79A35', 0.28)))
    return obs


def turban(s, z, col, y=0.0, x=0.0):
    """wound turban"""
    c = srgb(col)
    d = tuple(np.array(c[:3]) * 0.8)
    s.ell((x, y + 0.005, z), (0.120, 0.135, 0.060), c, 0.0, rot=(0.10, 0.10, 0))
    s.ell((x + 0.005, y + 0.01, z + 0.040), (0.110, 0.122, 0.055), d, 0.012, rot=(-0.10, -0.14, 0))
    s.ell((x, y + 0.01, z + 0.078), (0.085, 0.098, 0.050), c, 0.012, rot=(0.05, 0.1, 0))


def man(name, pose='stand', kurta='#F2EBDD', dhoti='#EFE6D3', turb='#D9481C', skin=SK2, seed=0.0, hair='#EDE8E0', waist=None):
    """man in kurta and dhoti. pose: 'stand', 'sit' (on something 0.46 m high) or 'cross' (cross-legged); turb=None for no turban"""
    s = SDF()
    ku = srgb(kurta)
    dh = srgb(dhoti)
    hz = {'stand': 1.565, 'sit': 1.215, 'cross': 0.800}[pose]
    o = hz - 1.565
    s.ell((0, -0.012, hz), (0.076, 0.092, 0.112), skin, 0)
    s.cap((0, 0, hz - 0.19), (0, -0.004, hz - 0.08), 0.050, 0.047, skin, 0.02)
    s.ell((0, -0.095, hz - 0.010), (0.014, 0.022, 0.024), skin, 0.012)
    [
        s.cap(
            (sx * 0.004, -0.099, hz - 0.038),
            (sx * 0.036, -0.086, hz - 0.052),
            0.0095,
            0.0055,
            srgb(hair if hair != '#EDE8E0' or seed else hair),
            0,
        )
        for sx in (-1, 1)
    ]
    s.ell((0, 0.025, hz + 0.01), (0.078, 0.080, 0.095), srgb(hair), 0)
    [s.ell((sx * 0.028, -0.0965, hz + 0.001), (0.0110, 0.009, 0.0085), BLK, 0) for sx in (-1, 1)]
    if turb:
        turban(s, hz + 0.090, turb)
        s.cap((0.03, 0.12, hz + 0.06), (0.05, 0.135, hz - 0.22), 0.040, 0.034, srgb(turb), 0.02, flat=(1, 0.4, 1))
    zs = hz - 0.215
    s.cap((-0.150, 0, zs), (0.150, 0, zs), 0.062, 0.062, ku, 0.05)
    s.ell((0, 0.0, zs - 0.16), (0.170, 0.112, 0.23), ku, 0.05)
    if pose == 'stand':
        s.fn(
            _revolve(lambda t: 0.205 - 0.045 * t, lambda t: 0.150 - 0.040 * t, 0.62, 1.22, 0.045, 9, seed),
            (-0.24, -0.2, 0.62),
            (0.24, 0.2, 1.22),
            ku,
            0.03,
        )
        for sx, sy in ((1, -0.13), (-1, 0.12)):
            s.chain([(sx * 0.085, 0, 0.80), (sx * 0.10, sy * 0.55, 0.45), (sx * 0.09, sy, 0.11)], [0.115, 0.095, 0.062], dh, 0.03)
            s.ell((sx * 0.09, sy - 0.05, 0.04), (0.043, 0.115, 0.042), srgb('#4A2C1B'), 0)
        arm(s, (0.170, 0, zs), (0.255, -0.05, zs - 0.26), (0.265, -0.25, zs - 0.33), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
        arm(s, (-0.170, 0, zs), (-0.240, 0.06, zs - 0.26), (-0.245, -0.02, zs - 0.50), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
    elif pose == 'sit':
        s.fn(
            _revolve(lambda t: 0.195 - 0.03 * t, lambda t: 0.15 - 0.03 * t, 0.47, 0.86, 0.03, 9, seed),
            (-0.22, -0.2, 0.47),
            (0.22, 0.2, 0.86),
            ku,
            0.03,
        )
        for sx in (1, -1):
            s.cap((sx * 0.085, -0.02, 0.56), (sx * 0.125, -0.42, 0.55), 0.100, 0.080, dh, 0.04)
            s.cap((sx * 0.125, -0.42, 0.54), (sx * 0.12, -0.44, 0.13), 0.078, 0.058, dh, 0.03)
            s.ell((sx * 0.12, -0.50, 0.04), (0.043, 0.115, 0.040), srgb('#4A2C1B'), 0)
        s.ell((0, -0.17, 0.60), (0.175, 0.22, 0.075), ku, 0.03)
        arm(s, (0.170, 0, zs), (0.235, -0.08, zs - 0.27), (0.13, -0.36, 0.665), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
        arm(s, (-0.170, 0, zs), (-0.235, -0.08, zs - 0.27), (-0.13, -0.36, 0.665), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
    else:
        s.fn(
            _revolve(lambda t: 0.20 - 0.03 * t, lambda t: 0.16 - 0.04 * t, 0.02, 0.42, 0.03, 9, seed),
            (-0.22, -0.2, 0.02),
            (0.22, 0.2, 0.42),
            ku,
            0.03,
        )
        for sx in (1, -1):
            s.cap((sx * 0.09, -0.03, 0.11), (sx * 0.33, -0.26, 0.10), 0.100, 0.075, dh, 0.04)
            s.cap((sx * 0.33, -0.26, 0.09), (-sx * 0.07, -0.38, 0.065), 0.070, 0.048, dh, 0.03)
        arm(s, (0.170, 0, zs), (0.265, -0.05, zs - 0.25), (0.24, -0.27, 0.20), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
        arm(s, (-0.170, 0, zs), (-0.27, -0.10, zs - 0.20), (-0.12, -0.30, zs - 0.06), ku, skin, full=True, r=(0.056, 0.046, 0.036, 0.029))
    if waist:
        w = srgb(waist)
        s.chain(
            [(0.095, 0.075, zs + 0.045), (0, 0.100, zs + 0.060), (-0.095, 0.075, zs + 0.045)],
            [0.036, 0.040, 0.036],
            w,
            0.012,
            flat=(1, 0.7, 1),
        )
        for sx, L_ in ((1, 0.34), (-1, 0.27)):
            s.chain(
                [
                    (sx * 0.095, 0.070, zs + 0.045),
                    (sx * 0.110, -0.045, zs + 0.035),
                    (sx * 0.090, -0.118, zs - 0.08),
                    (sx * 0.085, -0.128, zs - L_),
                ],
                [0.036, 0.040, 0.044, 0.046],
                w,
                0.012,
                flat=(1, 0.42, 1),
            )
    obs = [s.obj(name, 0.0115, fig_mat())]
    if pose == 'stand':
        L = MB()
        L.tube([(0.27, -0.29, 1.42), (0.275, -0.31, 0.8), (0.28, -0.33, 0.0)], 0.016, 7, srgb('#A77B45'))
        obs.append(L.obj(name + '_stick', m_vcol('stickv', 0.7, 0.2, 0.2)))
    return obs


def kid(name, shirt, shorts, pose='run', skin=SK1, girl=False, seed=0.0):
    """child about 1.15 m tall. pose: 'run' or 'kite' (holding a string)"""
    s = SDF()
    sh = srgb(shirt)
    so = srgb(shorts)
    hz = 1.02
    s.ell((0, -0.01, hz), (0.078, 0.090, 0.102), skin, 0)
    s.ell((0, 0.015, hz + 0.028), (0.085, 0.092, 0.092), BLK, 0)
    s.cap((0, 0, 0.86), (0, 0, 0.95), 0.036, 0.036, skin, 0.02)
    [s.ell((sx * 0.030, -0.090, hz + 0.004), (0.011, 0.010, 0.010), BLK, 0) for sx in (-1, 1)]
    if girl:
        for sx in (-1, 1):
            s.chain([(sx * 0.075, 0.04, hz), (sx * 0.115, 0.06, hz - 0.12), (sx * 0.11, 0.07, hz - 0.22)], [0.026, 0.024, 0.014], BLK, 0.01)
            s.ell((sx * 0.11, 0.07, hz - 0.20), (0.03, 0.02, 0.02), srgb('#E03A4E'), 0)
    s.ell((0, 0, 0.70), (0.105, 0.078, 0.15), sh, 0.03)
    s.cap((-0.085, 0, 0.825), (0.085, 0, 0.825), 0.040, 0.040, sh, 0.04)
    if girl:
        s.fn(
            _revolve(lambda t: 0.20 - 0.10 * t, lambda t: 0.18 - 0.10 * t, 0.34, 0.66, 0.06, 11, seed),
            (-0.22, -0.2, 0.34),
            (0.22, 0.2, 0.66),
            so,
            0.02,
        )
    else:
        s.ell((0, 0, 0.545), (0.102, 0.080, 0.075), so, 0.02)
    if pose == 'run':
        L = [((0.05, 0, 0.52), (0.06, -0.17, 0.36), (0.055, -0.10, 0.10)), ((-0.05, 0, 0.52), (-0.055, 0.06, 0.30), (-0.05, 0.27, 0.24))]
        A = [((0.10, 0, 0.815), (0.17, 0.12, 0.70), (0.17, 0.02, 0.58)), ((-0.10, 0, 0.815), (-0.17, -0.10, 0.70), (-0.13, -0.26, 0.74))]
    elif pose == 'kite':
        L = [((0.05, 0, 0.52), (0.07, -0.02, 0.30), (0.08, -0.02, 0.06)), ((-0.05, 0, 0.52), (-0.06, 0.03, 0.30), (-0.08, 0.06, 0.06))]
        A = [((0.10, 0, 0.815), (0.16, -0.12, 0.86), (0.07, -0.25, 1.02)), ((-0.10, 0, 0.815), (-0.15, -0.13, 0.72), (-0.03, -0.24, 0.82))]
    else:
        L = [((0.05, 0, 0.52), (0.05, 0.0, 0.30), (0.05, 0.01, 0.06)), ((-0.05, 0, 0.52), (-0.05, 0.0, 0.30), (-0.05, 0.01, 0.06))]
        A = [((0.10, 0, 0.815), (0.15, 0.03, 0.64), (0.14, -0.03, 0.47)), ((-0.10, 0, 0.815), (-0.15, 0.03, 0.64), (-0.14, -0.03, 0.47))]
    for a, b, c in L:
        if not girl:
            s.cap(a, tuple(np.array(a) + (np.array(b) - np.array(a)) * 0.75), 0.062, 0.060, so, 0.02)
        s.cap(a, b, 0.045, 0.036, skin, 0.01)
        s.cap(b, c, 0.034, 0.026, skin, 0.01)
        f = np.array(c) + np.array([0, -0.03, -0.02])
        s.ell(tuple(f), (0.030, 0.062, 0.026), skin, 0.02)
    for a, b, c in A:
        arm(s, a, b, c, sh, skin, r=(0.034, 0.030, 0.023, 0.020))
    return [s.obj(name, 0.010, fig_mat())]


# --------------------------------------------------------------------
# animals
# --------------------------------------------------------------------


def cow(name, body='#E9E0D0', shade='#7F756C', horn='#5A5048', pose='stand', head=0.0, seed=1):
    """humped cow; head = how far it is lowered, scale it down for a calf"""
    s = SDF()
    c = srgb(body)
    dk = srgb('#2A2320')
    hn = srgb(horn)
    mz = srgb('#5B4A42')
    s.ell((0, 0, 0.96), (0.74, 0.285, 0.335), c, 0)
    s.ell((0.47, 0, 0.97), (0.33, 0.245, 0.36), c, 0.12)
    s.ell((-0.55, 0, 1.02), (0.30, 0.255, 0.31), c, 0.12)
    s.ell((-0.05, 0, 0.86), (0.50, 0.27, 0.29), c, 0.10)
    s.ell((0.40, 0, 1.37), (0.165, 0.095, 0.155), c, 0.12)
    hx, hzz = 1.08, 1.36 - head * 0.75
    if head:
        hx = 1.12
    s.cap((0.60, 0, 1.12), (hx - 0.10, 0, hzz - 0.02), 0.200, 0.118, c, 0.10, flat=(1, 0.70, 1))
    s.ell((0.74, 0, 0.93 - head * 0.1), (0.19, 0.038, 0.24), c, 0.06)
    nose = np.array([hx + 0.27, 0, hzz - 0.24]) if not head else np.array([hx + 0.20, 0, hzz - 0.27])
    s.cap((hx - 0.02, 0, hzz), tuple(nose), 0.108, 0.062, c, 0.05, flat=(1, 0.88, 1))
    s.ell(tuple(nose + np.array([0.012, 0, -0.008])), (0.062, 0.060, 0.058), mz, 0.02)
    for sy in (-1, 1):
        s.ell((hx - 0.055, sy * 0.185, hzz + 0.015), (0.045, 0.105, 0.055), c, 0.02, rot=(sy * -0.35, 0, sy * -0.25))
        s.ell((hx + 0.065, sy * 0.088, hzz + 0.0), (0.022, 0.014, 0.020), dk, 0)
        s.chain(
            [
                (hx - 0.045, sy * 0.06, hzz + 0.09),
                (hx - 0.06, sy * 0.135, hzz + 0.19),
                (hx - 0.03, sy * 0.150, hzz + 0.31),
                (hx + 0.015, sy * 0.115, hzz + 0.40),
            ],
            [0.033, 0.028, 0.020, 0.008],
            hn,
            0.008,
        )
        s.chain(
            [(0.50, sy * 0.135, 0.85), (0.51 + sy * 0.03, sy * 0.135, 0.46), (0.50 + sy * 0.05, sy * 0.135, 0.08)],
            [0.115, 0.060, 0.044],
            c,
            0.05,
        )
        s.ell((0.515 + sy * 0.05, sy * 0.135, 0.035), (0.066, 0.052, 0.045), dk, 0.0)
        s.ell((-0.60, sy * 0.15, 0.86), (0.20, 0.115, 0.27), c, 0.06)
        s.chain(
            [(-0.60, sy * 0.16, 0.70), (-0.70 + sy * 0.03, sy * 0.155, 0.44), (-0.63 + sy * 0.05, sy * 0.15, 0.08)],
            [0.115, 0.056, 0.044],
            c,
            0.05,
        )
        s.ell((-0.615 + sy * 0.05, sy * 0.15, 0.035), (0.066, 0.052, 0.045), dk, 0)
    s.chain([(-0.82, 0, 1.20), (-0.90, 0.01, 1.02), (-0.90, 0.02, 0.72), (-0.89, 0.02, 0.50)], [0.036, 0.024, 0.018, 0.014], c, 0.03)
    s.ell((-0.89, 0.02, 0.44), (0.034, 0.034, 0.10), dk, 0.01)

    def paint(v, col):
        m = np.abs(col - np.array(c[:3])).sum(1) < 1e-3
        g = (fbm(v * 2.2 + seed, 3, seed) - 0.5) * 0.8
        k = np.clip(
            smoothstep(0.55, 1.0, v[:, 0] + g * 0.5) * 0.55
            + smoothstep(1.28, 1.48, v[:, 2]) * smoothstep(0.1, 0.3, v[:, 0]) * 0.8
            + smoothstep(0.45, 0.10, v[:, 2]) * 0.45
            + g * 0.25,
            0,
            1,
        )[:, None]
        col[m] = (np.array(c[:3]) * (1 - k) + np.array(srgb(shade)[:3]) * k)[m]
        return col

    o = s.obj(name, 0.018, m_vcol('hide', 0.72, 0.2, 0.10, 0.12, 30), None, paint)
    N = MB()
    a = np.linspace(0, 6.283, 22)
    n0 = np.array([0.60, 0, 1.12])
    n1 = np.array([hx - 0.10, 0, hzz - 0.02])
    ax = (n1 - n0) / np.linalg.norm(n1 - n0)
    ctr = n0 + (n1 - n0) * 0.52
    vv = np.array([-ax[2], 0, ax[0]])
    rr = 0.175
    N.tube(
        ctr + np.cos(a)[:, None] * vv * rr + np.sin(a)[:, None] * np.array([0, 1.0, 0]) * rr * 0.74,
        0.015,
        6,
        srgb('#C5402B')[:3],
        cap=False,
    )
    bl = ctr - vv * rr
    N.lathe(
        [(0.001, 0), (0.035, -0.01), (0.03, -0.05), (0.042, -0.075), (0.001, -0.07)],
        10,
        TRS(tuple(bl + np.array([0, 0, -0.005]))),
        srgb('#C9963A'),
    )
    return [o, N.obj(name + '_bell', m_vcol('belt', 0.6, 0.3, 0.1))]


def goat(name, body='#3A2A22', patch='#D9CBB8', seed=1, head=0.0):
    """goat with patches; head = how far it is lowered"""
    s = SDF()
    c = srgb(body)
    dk = srgb('#1C1614')
    s.ell((0, 0, 0.50), (0.33, 0.125, 0.155), c, 0)
    s.ell((0.20, 0, 0.52), (0.16, 0.115, 0.17), c, 0.05)
    s.ell((-0.23, 0, 0.53), (0.15, 0.118, 0.15), c, 0.05)
    hz = 0.84 - head
    s.cap((0.27, 0, 0.58), (0.40, 0, hz - 0.02), 0.085, 0.055, c, 0.05)
    s.cap((0.41, 0, hz), (0.56, 0, hz - 0.09), 0.056, 0.034, c, 0.03)
    s.ell((0.50, 0, hz - 0.15), (0.018, 0.012, 0.05), c, 0.02)
    for sy in (-1, 1):
        s.ell((0.38, sy * 0.075, hz - 0.06), (0.030, 0.016, 0.085), c, 0.01, rot=(sy * 0.35, 0, 0))
        s.chain(
            [(0.385, sy * 0.028, hz + 0.045), (0.35, sy * 0.045, hz + 0.12), (0.29, sy * 0.055, hz + 0.16)],
            [0.016, 0.013, 0.005],
            srgb('#5A5048'),
            0.005,
        )
        s.chain(
            [(0.22, sy * 0.065, 0.45), (0.225 + sy * 0.02, sy * 0.065, 0.24), (0.22 + sy * 0.03, sy * 0.065, 0.03)],
            [0.050, 0.024, 0.019],
            c,
            0.02,
        )
        s.chain([(-0.26, sy * 0.07, 0.47), (-0.30, sy * 0.07, 0.25), (-0.27 + sy * 0.02, sy * 0.07, 0.03)], [0.062, 0.024, 0.019], c, 0.02)
    s.cap((-0.36, 0, 0.60), (-0.42, 0, 0.67), 0.025, 0.014, c, 0.02)

    def paint(v, col):
        m = (np.abs(col - np.array(c[:3])).sum(1) < 1e-3) & (fbm(v * 4 + seed, 2, seed) > 0.56)
        col[m] = srgb(patch)[:3]
        return col

    return [s.obj(name, 0.011, m_vcol('hide', 0.72, 0.2, 0.10, 0.12, 30), None, paint)]


def hen(name, body='#8A4320', tail='#3A1E14', rooster=False, peck=False, seed=1):
    """hen, or a rooster; peck=True puts the head down"""
    s = SDF()
    c = srgb(body)
    red = srgb('#C4201C')
    yl = srgb('#D9962A')
    t = srgb(tail)
    s.ell((0, 0, 0.21), (0.115, 0.072, 0.078), c, 0, rot=(0, -0.15, 0))
    s.ell((0.02, 0, 0.205), (0.085, 0.082, 0.062), c, 0.02)
    hp = np.array([0.155, 0, 0.335]) if not peck else np.array([0.20, 0, 0.085])
    s.cap((0.075, 0, 0.235), tuple(hp), 0.050, 0.026, c, 0.03)
    s.ell(tuple(hp + np.array([0.01, 0, 0.008])), (0.034, 0.026, 0.030), c, 0.01)
    d = np.array([0.045, 0, -0.008]) if not peck else np.array([0.025, 0, -0.045])
    s.cap(tuple(hp + d * 0.6), tuple(hp + d * 1.35), 0.011, 0.003, yl, 0)
    s.ell(tuple(hp + np.array([0.008, 0, 0.042])), (0.030 if rooster else 0.020, 0.007, 0.022 if rooster else 0.012), red, 0)
    s.ell(tuple(hp + d * 0.7 + np.array([0, 0, -0.026])), (0.009, 0.009, 0.016), red, 0)
    n = 6 if rooster else 4
    for i in range(n):
        a = 0.55 + i * 0.22
        q = 0.20 if rooster else 0.11
        s.chain(
            [
                (-0.09, 0, 0.235),
                (-0.09 - math.cos(a) * q * 0.6, (i % 2 - 0.5) * 0.02, 0.235 + math.sin(a) * q * 0.75),
                (-0.09 - math.cos(a) * q * 1.15, (i % 2 - 0.5) * 0.035, 0.235 + math.sin(a) * q * (0.75 if rooster else 1.0)),
            ],
            [0.022, 0.018, 0.008],
            t,
            0.01,
        )
    for sy in (-1, 1):
        s.cap((0, sy * 0.035, 0.16), (0.005, sy * 0.035, 0.012), 0.012, 0.007, yl, 0.01)
        s.ell((0.02, sy * 0.035, 0.006), (0.028, 0.016, 0.006), yl, 0)
    return [s.obj(name, 0.0075, m_vcol('feather', 0.6, 0.3, 0.18, 0.4, 60))]


def peacock(seed=3):
    """peacock with a long folded train"""
    s = SDF()
    bl = srgb('#0B4DA2')
    gr = srgb('#1F7A4A')
    wg = srgb('#B99B72')
    dk = srgb('#1A1A1E')
    g = np.random.default_rng(seed)
    s.ell((0, 0, 0.40), (0.20, 0.105, 0.115), gr, 0, rot=(0, -0.25, 0))
    s.ell((0.10, 0, 0.42), (0.13, 0.10, 0.125), bl, 0.05)
    for sy in (-1, 1):
        s.ell((-0.05, sy * 0.075, 0.40), (0.17, 0.045, 0.075), wg, 0.01, rot=(0, -0.2, 0))
        s.chain([(0.01, sy * 0.05, 0.32), (-0.02, sy * 0.05, 0.17), (0.02, sy * 0.05, 0.015)], [0.030, 0.013, 0.010], srgb('#7A6A58'), 0.01)
        s.ell((0.05, sy * 0.05, 0.008), (0.045, 0.022, 0.008), srgb('#7A6A58'), 0)
    s.chain([(0.17, 0, 0.48), (0.25, 0, 0.62), (0.265, 0, 0.76), (0.30, 0, 0.84)], [0.070, 0.042, 0.030, 0.027], bl, 0.04)
    s.ell((0.312, 0, 0.853), (0.040, 0.027, 0.030), bl, 0.01)
    s.cap((0.345, 0, 0.848), (0.385, 0, 0.835), 0.011, 0.003, srgb('#8A8478'), 0)
    s.ell((0.325, 0, 0.866), (0.022, 0.0285, 0.007), srgb('#F2F2F0'), 0)
    s.ell((0.328, 0, 0.853), (0.010, 0.0290, 0.008), dk, 0)
    o = [s.obj('pea', 0.0095, m_vcol('feather', 0.6, 0.3, 0.18, 0.4, 60))]
    C = MB()
    for i in range(7):
        a = (i - 3) * 0.16
        C.tube([(0.305, a * 0.05, 0.878), (0.285 + math.sin(a) * 0.06, a * 0.22, 0.955)], 0.0025, 4, (0.02, 0.10, 0.30))
        C.lathe([(0.001, -0.012), (0.011, 0), (0.001, 0.012)], 6, TRS((0.285 + math.sin(a) * 0.06, a * 0.22, 0.957)), (0.02, 0.22, 0.50))
    # train: long feathers trailing on the ground, with eye spots
    n = 170
    cg = [np.array(srgb(c)[:3]) for c in ('#2F8A3C', '#4C9A3A', '#7E9C2E', '#1E7A5A')]
    prof = lambda d: 0.455 - 0.13 * (d / 1.5) - 0.075 * (d / 1.5) ** 2  # shared droop: short feathers lie on top of long ones
    for i in range(n - 1, -1, -1):
        t = i / n
        L = 0.34 + 1.16 * t**0.85 + g.normal(0, 0.03)
        a = np.clip(g.normal(0, 0.155), -0.36, 0.36) * (0.75 + 0.35 * t)
        k = 9
        u = np.linspace(0, 1, k)
        x = -0.15 - u * L * math.cos(a)
        y = u * L * math.sin(a) + g.normal(0, 0.015)
        z = prof(u * L) + (1 - t) * 0.050 * u**0.5 + g.uniform(0, 0.006) - 0.35 * a * a
        w = 0.011 + 0.027 * np.sin(np.clip(u, 0, 1) * np.pi * 0.92) ** 0.8
        P = np.stack([x, y, z], 1)
        S = np.array([math.sin(a), math.cos(a), 0])
        c = cg[g.integers(4)] * g.uniform(0.6, 1.2)
        C.sheet(np.stack([P - S * w[:, None], P + np.array([0, 0, 0.006]), P + S * w[:, None]], 1), c)
        q = P[-2] * 0.4 + P[-1] * 0.6 + np.array([0, 0, 0.012])
        sc_ = 0.80 + 0.45 * t
        for r_, cc, dz in ((0.036, '#C08A2A', 0), (0.025, '#22B0B0', 0.0035), (0.0135, '#0E1F66', 0.007)):
            m = 11
            an = np.linspace(0, 6.283, m, endpoint=False)
            C.add(
                np.concatenate([[q + [0, 0, dz]], q + np.stack([np.cos(an) * r_ * 1.25 * sc_, np.sin(an) * r_ * sc_, np.full(m, dz)], 1)]),
                None,
                np.stack([np.zeros(m, int), 1 + np.arange(m), 1 + (np.arange(m) + 1) % m], 1),
                srgb(cc),
            )
    o.append(C.obj('pea_train', m_vcol('train', 0.45, 0.5, 0.1), False))
    return o

"""Trees and plants. Branches grow towards points scattered in the crown, so no two trees match."""

from scipy.spatial import cKDTree
from toolkit import *
from materials import *

LEAF_T = np.array([[0, 1, 4], [1, 3, 4], [0, 4, 2], [4, 3, 2]])


def leaves(P, A, N, L, W, col, fold=0.18, droop=0.12):
    """P base, A axis, N normal, all (n,3)"""
    S = norm(np.cross(A, N))
    N = norm(np.cross(S, A))
    n = len(P)
    L = L[:, None]
    W = W[:, None]
    base = P
    tip = P + A * L - np.array([0, 0, 1]) * L * droop
    mid = P + A * L * 0.45
    l = mid - S * W / 2 + N * W * fold
    r = mid + S * W / 2 + N * W * fold
    V = np.stack([base, l, r, tip, mid], 1).reshape(-1, 3)
    t = (LEAF_T[None] + np.arange(n)[:, None, None] * 5).reshape(-1, 3)
    return V.astype(np.float32), t, np.repeat(col, 5, 0)


def grow(attr, start, step=0.24, di=4.0, dk=0.5, iters=160, up=0.05, seed=0):
    """space colonisation: branches grow from start towards the points in attr -> nodes, parents"""
    g = np.random.default_rng(seed)
    A = attr.copy()
    if isinstance(start, tuple):
        nodes = [np.array(p, float) for p in start[0]]
        par = list(start[1])
    else:
        nodes = [np.array(p, float) for p in start]
        par = [-1] + list(range(len(start) - 1))
    for it in range(iters):
        if len(A) == 0:
            break
        X = np.array(nodes)
        tr = cKDTree(X)
        d, i = tr.query(A)
        ok = d < di
        if not ok.any():
            break
        D = np.zeros((len(X), 3))
        v = A[ok] - X[i[ok]]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        np.add.at(D, i[ok], v)
        act = np.unique(i[ok])
        new = []
        for k in act:
            dr = D[k]
            q = np.linalg.norm(dr)
            if q < 1e-3:
                dr = g.normal(0, 1, 3)
                q = np.linalg.norm(dr)
            dr = dr / q + g.normal(0, 0.16, 3) + np.array([0, 0, up])
            dr /= np.linalg.norm(dr)
            p = X[k] + dr * step
            if tr.query(p)[0] > step * 0.45:
                new.append((k, p))
        if not new:
            break
        for k, p in new:
            par.append(int(k))
            nodes.append(p)
        d2, _ = cKDTree(np.array([p for _, p in new])).query(A)
        A = A[d2 > dk]
    return np.array(nodes), np.array(par)


def tree(
    name,
    crowns,
    fork,
    n_attr=1300,
    leaf=(0.13, 0.09),
    per_tip=46,
    spread=0.42,
    cols=('#4C7A28', '#6E9433', '#3B6424'),
    seed=1,
    tip_r=0.012,
    trunk=None,
    dk=0.5,
    step=0.24,
    bark='#8A7560',
    leaf_mat=None,
    hang=0.2,
    rootsn=0,
    e=2.35,
    ret=False,
):
    """any tree. crowns = [(centre, radii), ...] is where leaves may be, fork = the first points of the trunk or limbs(...),
    n_attr = how finely it branches, per_tip = leaves per twig, hang = how much leaves droop"""
    g = np.random.default_rng(seed)
    obs = []
    vol = np.array([np.prod(r) for c, r in crowns]) ** 0.8
    k = g.choice(len(crowns), n_attr, p=vol / vol.sum())
    d = norm(g.normal(0, 1, (n_attr, 3)))
    d[:, 2] = np.where(d[:, 2] < -0.35, -d[:, 2], d[:, 2])
    rr = g.uniform(0, 1, (n_attr, 1)) ** 0.30
    C = np.array([c for c, r in crowns])
    Rr = np.array([r for c, r in crowns])
    A = C[k] + d * rr * Rr[k]
    X, par = grow(A, fork, step, 5.0, dk, 170, 0.04, seed)
    n = len(X)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[par[i]].append(i)
    rad = np.zeros(n)
    f0 = fork[0][0] if isinstance(fork, tuple) else fork[0]
    for i in range(n - 1, -1, -1):
        rad[i] = tip_r if not ch[i] else max(tip_r, sum(rad[c] ** e for c in ch[i]) ** (1 / e))
    B = MB()
    seen = np.zeros(n, bool)
    tips = [i for i in range(n) if not ch[i]]
    dep = np.zeros(n, int)
    for i in range(1, n):
        dep[i] = dep[par[i]] + 1
    for t in sorted(tips, key=lambda i: -dep[i]):
        c = [t]
        while par[c[-1]] >= 0 and not seen[c[-1]]:
            seen[c[-1]] = True
            c.append(par[c[-1]])
        if len(c) < 2:
            continue
        c = c[::-1]
        rr_ = rad[c].copy()
        rr_[0] = min(rr_[0], rr_[1] * 1.25)
        B.tube(X[c], rr_, 9 if rr_[0] > 0.06 else 5, srgb(bark), cap=False)
    # hanging roots
    if rootsn:
        cand = [i for i in range(n) if 0.03 < rad[i] < 0.16 and 3.0 < X[i][2] < 5.6 and np.hypot(X[i][0] - f0[0], X[i][1] - f0[1]) > 0.9]
        for i in g.choice(cand, min(rootsn, len(cand)), replace=False):
            p = X[i]
            m = 7
            full = g.uniform() < 0.07
            z1 = 0.0 if full else p[2] * g.uniform(0.45, 0.85)
            zz = np.linspace(p[2], z1, m)
            r0 = g.uniform(0.03, 0.055) if full else g.uniform(0.006, 0.014)
            for q in range(1 if full else g.integers(2, 4)):
                o = g.normal(0, 0.07, 2) * (q > 0)
                w = np.cumsum(g.normal(0, 0.025, (m, 2)), 0)
                B.tube(
                    np.stack([p[0] + o[0] + w[:, 0], p[1] + o[1] + w[:, 1], zz], 1), r0 * np.linspace(1, 0.8, m), 5, srgb(bark), cap=False
                )
    obs.append(B.obj(name + '_br', m_bark()))
    # leaves in clusters round the thin twigs
    tw = np.array([i for i in range(n) if rad[i] < tip_r * 2.1])
    w = np.array([1.6 if not ch[i] else 0.55 for i in tw])
    m = int(len(tips) * per_tip)
    s_ = g.choice(tw, m, p=w / w.sum())
    off = norm(g.normal(0, 1, (m, 3))) * (g.uniform(0, 1, (m, 1)) ** 0.5) * spread
    off[:, 2] *= 0.75
    P = X[s_] + off
    A_ = norm(off * 1.0 + g.normal(0, 0.5, (m, 3)) * spread + np.array([0, 0, -hang]) * spread)
    N_ = norm(np.array([0, 0, 1.0]) + g.normal(0, 0.55, (m, 3)))
    pal = np.array([srgb(c)[:3] for c in cols])
    q = fbm(P * 0.55 + seed, 3, seed)
    hgt = (P[:, 2] - P[:, 2].min()) / np.ptp(P[:, 2])
    mixk = np.clip(q * 1.5 - 0.35 + g.normal(0, 0.15, m), 0, 1)[:, None]
    c = pal[2] * (1 - mixk) + pal[0] * mixk
    mk2 = np.clip(hgt * 1.1 - 0.45 + g.normal(0, 0.2, m), 0, 1)[:, None]
    c = c * (1 - mk2) + pal[1] * mk2
    V, t, cc = leaves(P, A_, N_, leaf[0] * g.uniform(0.7, 1.2, m), leaf[1] * g.uniform(0.75, 1.15, m), c)
    obs.append(mesh_np(name + '_lv', V, t, leaf_mat or m_leaf(), False, cc))
    print(name, 'nodes', n, 'tips', len(tips), 'leaves', m, 'trunk r %.2f' % rad[0])
    return (obs, X, par, rad) if ret else obs


def limbs(base_z, specs, bx=0.0, by=0.0, k=9):
    """skeleton: trunk line then curved limbs. specs: (angle, reach, top z, leave-trunk z)"""
    N = [(bx, by, 0.3)]
    P = [-1]
    zs = np.arange(0.6, base_z + 0.01, 0.25)
    for z in zs:
        N.append((bx + 0.03 * math.sin(z * 2), by + 0.02 * z, z))
        P.append(len(N) - 2)
    for ang, reach, zt, z0 in specs:
        j = 1 + int(np.argmin(np.abs(zs - z0)))
        p0 = np.array(N[j])
        last = j
        m = max(4, int(math.hypot(reach, zt - z0) / 0.28))
        for i in range(1, m + 1):
            t = i / m
            r = reach * t**1.15
            z = p0[2] + (zt - p0[2]) * t**0.85
            a = ang + 0.25 * math.sin(t * 3 + ang * 5)
            N.append((p0[0] + r * math.cos(a), p0[1] + r * math.sin(a), z))
            P.append(last)
            last = len(N) - 1
    return N, P


def banyan(seed=4):
    """spreading banyan with buttressed trunk and hanging roots, 39,300 leaves"""
    sk = limbs(
        3.1,
        [
            (2.9, 3.0, 4.9, 2.1),
            (0.25, 2.9, 5.1, 2.3),
            (4.35, 2.5, 4.8, 2.4),
            (1.5, 2.4, 5.3, 2.6),
            (3.6, 1.6, 6.3, 3.0),
            (5.5, 1.7, 6.4, 3.0),
            (2.0, 0.7, 7.0, 3.1),
        ],
    )
    crowns = [
        ((-0.2, 0.2, 6.9), (4.0, 3.7, 2.5)),
        ((-3.7, 0.7, 5.9), (2.6, 2.4, 1.7)),
        ((3.7, 0.7, 6.0), (2.6, 2.5, 1.8)),
        ((-1.2, -2.9, 5.8), (2.7, 2.2, 1.6)),
        ((2.1, -2.0, 6.2), (2.3, 2.1, 1.6)),
        ((0.6, 2.9, 6.3), (2.9, 2.3, 1.8)),
        ((0.3, -0.1, 8.6), (2.7, 2.6, 1.5)),
    ]
    obs, X, par, rad = tree(
        'banyan',
        crowns,
        sk,
        5200,
        (0.15, 0.105),
        60,
        0.40,
        ('#507F2C', '#86A53B', '#355E22'),
        seed,
        0.011,
        rootsn=40,
        dk=0.36,
        step=0.24,
        e=2.12,
        ret=True,
    )
    s = SDF()
    c = srgb('#8C7963')
    g = np.random.default_rng(seed)
    for i in range(12):
        a = i * 2 * math.pi / 12 + g.uniform(-0.2, 0.2)
        r0 = g.uniform(0.42, 0.60)
        r1 = g.uniform(0.10, 0.22)
        tw = g.uniform(0.2, 0.6)
        pts = [
            (math.cos(a) * r0 * 1.9, math.sin(a) * r0 * 1.9, -0.15),
            (math.cos(a + tw * 0.3) * r0 * 1.05, math.sin(a + tw * 0.3) * r0 * 1.05, 0.35),
            (math.cos(a + tw * 0.7) * r0 * 0.70, math.sin(a + tw * 0.7) * r0 * 0.70, 1.2),
            (math.cos(a + tw) * r0 * 0.55, math.sin(a + tw) * r0 * 0.55, 2.1),
            (math.cos(a + tw * 1.3) * r1, math.sin(a + tw * 1.3) * r1 + 0.05, 3.0),
        ]
        s.chain(pts, [0.21, 0.19, 0.18, 0.15, 0.10], c, 0.10)
    s.cap((0, 0, -0.1), (0.03, 0.05, 2.9), 0.44, 0.26, c, 0.12)
    nl = len(sk[0])
    for i in range(1, nl):
        if X[i][2] > 1.9:
            s.cap(X[par[i]], X[i], max(rad[par[i]] * 0.95, 0.05), max(rad[i] * 0.95, 0.05), c, 0.14)
    obs.append(s.obj('banyan_trunk', 0.04, m_bark(), lambda P: (fbm(P * np.array([3, 3, 0.9], np.float32), 4, 8) - 0.5) * 0.11))
    return obs


def neem(name='neem', seed=7, H=8.0, leafn=95, n_attr=3600, cols=('#5B8A34', '#94AE48', '#3E6A28')):
    """round-headed tree about H tall; change cols, seed and H for other kinds"""
    k = H / 8.0
    sk = limbs(
        2.2 * k,
        [
            (0.4, 1.6 * k, 4.6 * k, 1.8 * k),
            (2.6, 1.7 * k, 4.7 * k, 2.0 * k),
            (4.6, 1.6 * k, 4.5 * k, 2.1 * k),
            (1.4, 0.8 * k, 5.6 * k, 2.2 * k),
        ],
    )
    crowns = [
        ((0, 0, 5.5 * k), (2.5 * k, 2.4 * k, 2.0 * k)),
        ((1.6 * k, 0.4 * k, 4.9 * k), (1.7 * k, 1.6 * k, 1.3 * k)),
        ((-1.7 * k, -0.2 * k, 5.1 * k), (1.7 * k, 1.6 * k, 1.3 * k)),
        ((0.2 * k, 0, 6.8 * k), (1.6 * k, 1.6 * k, 1.2 * k)),
    ]
    return tree(name, crowns, sk, n_attr, (0.13, 0.06), leafn, 0.36, cols, seed, 0.012, dk=0.36, step=0.24, e=2.2, bark='#7B6A57')


def chabutra(r=2.5, h=0.62):
    """round whitewashed platform around a tree trunk"""
    s = SDF()
    w = srgb('#EFE6D6')

    def f(P):
        a = np.arctan2(P[:, 1], P[:, 0])
        d = np.stack([np.hypot(P[:, 0], P[:, 1]) - r + 0.06 * (P[:, 2] / h - 1), np.abs(P[:, 2] - h / 2 + 0.1) - h / 2 - 0.1], 1) + 0.05
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - 0.05

    s.fn(f, (-r - 0.1, -r - 0.1, -0.2), (r + 0.1, r + 0.1, h), w, 0)

    def f2(P):
        d = np.stack([np.hypot(P[:, 0], P[:, 1]) - r - 0.07, np.abs(P[:, 2] - h + 0.05) - 0.06], 1) + 0.025
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - 0.025

    s.fn(f2, (-r - 0.1, -r - 0.1, h - 0.15), (r + 0.1, r + 0.1, h + 0.03), w, 0.02)

    def paint(v, c):
        q = np.hypot(v[:, 0], v[:, 1])
        a = np.arctan2(v[:, 1], v[:, 0])
        wob = (fbm(v * 5, 2, 7) - 0.5) * 0.04
        top = (q < r - 0.10) & (v[:, 2] > h - 0.12)
        c[top] = srgb('#B99570')[:3]
        side = (q > r - 0.12) & (v[:, 2] < h - 0.14)
        tri = np.abs(((a * r * 1.0 / 0.34) % 1) - 0.5) * 2
        m = side & (v[:, 2] + wob < 0.16 + 0.20 * (1 - tri))
        c[m] = srgb('#A3452A')[:3]
        m = (q > r - 0.1) & (v[:, 2] > h - 0.13)
        c[m] = srgb('#A3452A')[:3]
        return c

    return [s.obj('chabutra', 0.03, m_mud(), lambda P: (fbm(P * 1.5, 3, 61) - 0.5) * 0.05, paint)]


def palm(name='palm', h=9.0, seed=1, lean=0.9, kind='coco'):
    """kind 'coco' (coconut) or anything else for a date palm; lean = how far the top is off centre"""
    g = np.random.default_rng(seed)
    T = MB()
    L = MB()
    m = 26
    u = np.linspace(0, 1, m)
    ang = g.uniform(0, 6.28)
    pts = np.stack([lean * u**1.8 * math.cos(ang), lean * u**1.8 * math.sin(ang), u * h], 1)
    u2 = np.linspace(0, 1, 90)
    pp = np.stack([np.interp(u2, u, pts[:, k]) for k in range(3)], 1)
    r = (0.17 - 0.07 * u2 + 0.10 * np.exp(-u2 * 14)) * (1 + 0.07 * (np.arange(90) % 2))
    T.tube(pp, r, 10, srgb('#8D7B66'))
    top = pts[-1]
    nf = 26 if kind == 'coco' else 34
    gr = [np.array(srgb(c)[:3]) for c in ('#5E8A2F', '#7DA03A', '#456E27', '#A8A04A')]
    for i in range(nf):
        az = i * 2.399 + g.uniform(-0.2, 0.2)
        el = np.interp(i / nf, [0, 0.5, 1], [-0.45, 0.35, 1.25]) + g.uniform(-0.1, 0.1)
        ln = (3.1 if kind == 'coco' else 2.3) * g.uniform(0.85, 1.1)
        k = 16
        s = np.linspace(0, 1, k)
        e_ = el - s**1.3 * (1.35 if kind == 'coco' else 0.8)
        st = ln / (k - 1)
        dirh = np.array([math.cos(az), math.sin(az), 0])
        P = top + np.cumsum(
            np.concatenate([np.zeros((1, 3)), (np.cos(e_[:-1])[:, None] * dirh + np.sin(e_[:-1])[:, None] * np.array([0, 0, 1])) * st]), 0
        )
        c = gr[3] if i < 3 else gr[g.integers(3)] * g.uniform(0.8, 1.2)
        T.tube(P, 0.028 * (1 - 0.8 * s), 4, srgb('#8C8A45'), cap=False)
        side = np.cross(dirh, (0, 0, 1))
        nl = 44
        tl = np.linspace(0.10, 0.99, nl)
        for sg in (-1, 1):
            Q = np.stack([np.interp(tl, s, P[:, j]) for j in range(3)], 1)
            ax = np.gradient(Q, axis=0)
            ax = norm(ax)
            L_ = (0.75 if kind == 'coco' else 0.42) * np.sin(np.clip(tl * 1.02 + 0.12, 0, 1) * np.pi) ** 0.6 + 0.10
            d = norm(ax * 0.55 + sg * side * 1.0 + np.array([0, 0, -0.35 if kind == 'coco' else 0.15]) + g.normal(0, 0.07, (nl, 3)))
            w = 0.035
            Wv = ax * w / 2
            tip = Q + d * L_[:, None] + np.array([0, 0, -0.22 if kind == 'coco' else -0.03]) * L_[:, None]
            mid = Q + d * L_[:, None] * 0.5
            V = np.stack([Q - Wv * 0.6, Q + Wv * 0.6, mid + Wv, mid - Wv, tip], 1).reshape(-1, 3)
            b = np.arange(nl)[:, None] * 5
            L.add(V, b + np.array([0, 1, 2, 3]), b + np.array([3, 2, 4]), c)
    if kind == 'coco':
        for i in range(9):
            a = g.uniform(0, 6.28)
            p = top + np.array([math.cos(a) * 0.25, math.sin(a) * 0.25, -0.25 + g.uniform(-0.1, 0.1)])
            T.lathe([(0.001, -0.13), (0.09, -0.08), (0.11, 0.0), (0.08, 0.09), (0.001, 0.12)], 8, TRS(tuple(p)), srgb('#8E8A3C'))
    return [T.obj(name + '_t', m_vcol('ptrunk', 0.9, 0.1, 0.3, 0.6, 14)), L.obj(name + '_l', m_leaf('leaf_p', 0.3), False)]


def banana(name='banana', seed=1, h=2.4):
    """banana plant with torn leaves"""
    g = np.random.default_rng(seed)
    T = MB()
    L = MB()
    for st in range(3):
        bx, by = g.normal(0, 0.35, 2)
        hh = h * g.uniform(0.6, 1.0)
        T.tube([(bx, by, 0), (bx + 0.03, by, hh * 0.5), (bx + 0.05, by + 0.02, hh)], [0.13, 0.10, 0.06], 9, srgb('#8FA05A'))
        for i in range(7):
            az = i * 2.4 + g.uniform(-0.3, 0.3)
            el = np.interp(i / 7, [0, 1], [0.35, 1.35])
            ln = g.uniform(1.5, 2.1) * hh / h
            k = 14
            s = np.linspace(0, 1, k)
            e_ = el - s**1.5 * 1.5
            dh = np.array([math.cos(az), math.sin(az), 0])
            P = np.array([bx + 0.05, by + 0.02, hh]) + np.cumsum(
                np.concatenate(
                    [np.zeros((1, 3)), (np.cos(e_[:-1])[:, None] * dh + np.sin(e_[:-1])[:, None] * np.array([0, 0, 1])) * ln / (k - 1)]
                ),
                0,
            )
            side = np.cross(dh, (0, 0, 1))
            w = 0.27 * np.clip(np.sin(np.clip((s - 0.12) / 0.88, 0, 1) ** 0.7 * np.pi), 0, 1) ** 0.55 + 0.012
            c = np.array(srgb(['#6FA23A', '#86B548', '#558A2E'][g.integers(3)])[:3])
            G = np.stack(
                [
                    P + side * (w * q)[:, None] + np.array([0, 0, 1]) * (abs(q) * w * 0.30 + (0.02 * np.sin(s * 40 + q)) * abs(q))[:, None]
                    for q in (-1, -0.5, 0, 0.5, 1)
                ],
                1,
            )
            cc = np.tile(c, (k, 5, 1))
            cc[:, 2] = np.array(srgb('#C3CF7A')[:3])
            L.sheet(G, cc)
    return [T.obj(name + '_t', m_vcol('btrunk', 0.7, 0.3, 0.3, 0.3, 9)), L.obj(name + '_l', m_leaf('leaf_b', 0.45), True)]


# --------------------------------------------------------------------
# small plants, for scattering
# --------------------------------------------------------------------


def tuft(name, n=26, h=0.24, spread=0.10, cols=('#7C8F3A', '#A8A452', '#5F7A2E'), w=0.010, seed=1, lean=0.5):
    """tuft of grass or young wheat; use it with scatter()"""
    g = np.random.default_rng(seed)
    az = g.uniform(0, 6.283, n)
    r = np.abs(g.normal(0, spread, n))
    b = np.stack([np.cos(az) * r, np.sin(az) * r, np.zeros(n)], 1)
    a2 = az + g.normal(0, 0.7, n)
    H = h * g.uniform(0.55, 1.15, n)
    ln = lean * g.uniform(0.3, 1.2, n)
    d = np.stack([np.cos(a2), np.sin(a2), np.zeros(n)], 1)
    s = np.stack([-d[:, 1], d[:, 0], np.zeros(n)], 1)
    u = np.array([0, 0.4, 0.75, 1.0])
    C = (
        b[:, None]
        + np.array([0, 0, 1.0]) * (H[:, None, None] * (u - 0.25 * ln[:, None] * u**2)[..., None])
        + d[:, None] * (H[:, None] * ln[:, None] * u**2)[..., None]
    )
    ww = (w * (1 - u**2 * 0.95))[None, :, None] / 2
    V = np.stack([C - s[:, None] * ww, C + s[:, None] * ww], 2).reshape(-1, 3)
    k = 8
    i = np.arange(3) * 2
    q = (np.stack([i, i + 1, i + 3, i + 2], -1)[None] + np.arange(n)[:, None, None] * k).reshape(-1, 4)
    pal = np.array([srgb(c)[:3] for c in cols])
    c = pal[g.integers(0, len(pal), n)] * g.uniform(0.7, 1.2, (n, 1))
    cc = np.repeat((c[:, None] * (0.55 + 0.55 * u)[None, :, None]), 2, 1).reshape(-1, 3)
    return mesh_np(name, V, q, m_leaf('grass', 0.35), False, cc)


def flower(name, col, n=5, seed=1):
    """a small clump of n wildflowers; use it with scatter()"""
    q = np.random.default_rng(seed)
    M = MB()
    for i in range(n):
        x, y = q.normal(0, 0.07, 2)
        h_ = q.uniform(0.16, 0.30)
        lx, ly = q.normal(0, 0.03, 2)
        M.tube([(x, y, 0), (x + lx, y + ly, h_)], 0.004, 3, srgb('#7E9A3C'), False)
        c_ = np.array([x + lx, y + ly, h_])
        for k in range(6):
            a_ = k * math.pi / 3 + q.uniform(-0.2, 0.2)
            d_ = np.array([math.cos(a_), math.sin(a_), 0.25])
            w_ = np.array([-math.sin(a_), math.cos(a_), 0]) * 0.011
            M.add(
                [c_, c_ + d_ * 0.020 + w_, c_ + d_ * 0.036, c_ + d_ * 0.020 - w_],
                [[0, 1, 2, 3]],
                None,
                np.array(srgb(col)[:3]) * q.uniform(0.85, 1.1),
            )
        M.lathe([(0.001, 0.010), (0.009, 0.006), (0.001, -0.002)], 6, TRS(tuple(c_)), srgb('#E9B01E'))
    return M.obj(name, m_leaf('petal2', 0.3, 0.5), False)


def mustard(name, seed=1, size=0.5, n=9, h=1.0):
    """mustard plants in flower; use it with scatter()"""
    g = np.random.default_rng(seed)
    M = MB()
    st = srgb('#7E9A3C')[:3]
    fl = [np.array(srgb(c)[:3]) for c in ('#F4CB16', '#F7D93A', '#E3B30E')]
    P = []
    A = []
    Nn = []
    Lf = []
    Cc = []
    for i in range(n):
        x, y = g.uniform(-size / 2, size / 2, 2)
        hh = h * g.uniform(0.8, 1.12)
        lx, ly = g.normal(0, 0.07, 2)
        M.tube([(x, y, 0), (x + lx * 0.5, y + ly * 0.5, hh * 0.55), (x + lx, y + ly, hh)], [0.010, 0.008, 0.004], 3, st, False)
        for k in range(5):
            a = g.uniform(0, 6.283)
            z = hh * g.uniform(0.12, 0.65)
            P.append([x + lx * z / hh, y + ly * z / hh, z])
            A.append([math.cos(a), math.sin(a), 0.25])
            Nn.append([0, 0, 1])
            Lf.append(g.uniform(0.10, 0.20))
            Cc.append(np.array(srgb('#668C33')[:3]) * g.uniform(0.7, 1.25))
        for b in range(4):
            a = g.uniform(0, 6.283)
            r = g.uniform(0.0, 0.13)
            cx, cy, cz = x + lx + math.cos(a) * r, y + ly + math.sin(a) * r, hh + g.uniform(-0.16, 0.05)
            for f in range(8):
                q = np.array([cx, cy, cz]) + g.normal(0, 0.028, 3)
                v = norm(g.normal(0, 1, 3))
                w_ = norm(np.cross(v, (0, 0.3, 1)))
                e = 0.021
                M.add([q - v * e, q - w_ * e, q + v * e, q + w_ * e], [[0, 1, 2, 3]], None, fl[g.integers(3)])
    V, t, c = leaves(np.array(P), norm(np.array(A)), np.array(Nn, float), np.array(Lf), np.array(Lf) * 0.5, np.array(Cc))
    M.add(V, None, t, c)
    return M.obj(name, m_leaf('leaf_m', 0.35), False)


def bush(
    name,
    r=(0.6, 0.6, 0.5),
    n=1500,
    leaf=(0.085, 0.05),
    cols=('#5C8A33', '#7F9E42', '#3E6726'),
    flowers=0,
    fcol=('#D81B72', '#E8408F'),
    seed=1,
    lift=0.0,
):
    """bush of leaves; flowers = how many, fcol = their colours"""
    g = np.random.default_rng(seed)
    r = np.array(r)
    d = norm(g.normal(0, 1, (n, 3)))
    d[:, 2] = np.abs(d[:, 2]) * 1.1 - 0.25
    q = g.uniform(0.55, 1.05, (n, 1))
    lump = 1 + 0.35 * (fbm(d * 2.2 + seed, 2, seed)[:, None] - 0.5) * 2
    P = d * r * q * lump + np.array([0, 0, r[2] * 0.55 + lift])
    P[:, 2] = np.maximum(P[:, 2], 0.02)
    pal = np.array([srgb(c)[:3] for c in cols])
    k = np.clip(P[:, 2] / (r[2] * 1.7) + g.normal(0, 0.2, n), 0, 1)[:, None]
    c = pal[2] * (1 - k) + pal[1] * k
    c = c * 0.6 + pal[0] * 0.4
    A = norm(d + g.normal(0, 0.5, (n, 3)))
    N_ = norm(np.array([0, 0, 1.0]) + d * 0.5 + g.normal(0, 0.4, (n, 3)))
    V, t, cc = leaves(P, A, N_, leaf[0] * g.uniform(0.7, 1.2, n), leaf[1] * g.uniform(0.7, 1.2, n), c)
    M = MB()
    M.add(V, None, t, cc)
    if flowers:
        i = g.choice(n, flowers)
        cl = np.repeat(i, 5)
        m = len(cl)
        Pf = P[cl] * 1.03 + g.normal(0, 0.035, (m, 3))
        fc = np.array([srgb(c)[:3] for c in fcol])[g.integers(0, len(fcol), m)] * g.uniform(0.75, 1.2, (m, 1))
        V, t, cc = leaves(Pf, norm(d[cl] + g.normal(0, 0.8, (m, 3))), norm(g.normal(0, 1, (m, 3))), np.full(m, 0.055), np.full(m, 0.05), fc)
        M.add(V, None, t, cc)
    return M.obj(name, m_leaf('leaf_bush', 0.38), False)

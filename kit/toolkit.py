"""Modelling toolkit used by every part and scene.

  MB       collects tubes, boxes, lathe shapes and sheets into one mesh with a colour per point
  SDF      soft modelling: blobs, capsules and boxes that melt together (people, animals, mud walls)
  terrain  makes the ground from a height function
  scatter  places thousands of copies of a few objects (grass, crops, trees)
  place    moves things, clone copies them, lamp and text add lights and signs
  NB       a short way to write shader nodes
  fbm      smooth noise, for bumps, colour variation and terrain

Units are metres, z is up. Colours are linear RGB; srgb('#C2185B') converts a hex colour.
"""

import bpy, math, os, numpy as np
from mathutils import Vector, Matrix, Euler
from skimage.measure import marching_cubes

KIT = os.path.dirname(os.path.abspath(__file__))
R = np.random.default_rng(11)


# ---------------------------------------------------------------- colour
def srgb(h, a=1.0):
    """hex colour as seen on screen -> linear RGBA, which is what Blender wants"""
    h = h.lstrip('#')
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple((x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (a,)


# ---------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    h = (
        ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + iz.astype(np.int64) * 1440662683 + seed * 1274126177
    ) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float32) / float(0xFFFFFF)


def vnoise(p, seed=0):
    """smooth random values 0..1 for points of shape (..., 2) or (..., 3)"""
    p = np.asarray(p, np.float32)
    if p.shape[-1] == 2:
        p = np.concatenate([p, np.zeros(p.shape[:-1] + (1,), np.float32)], -1)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    x, y, z = i[..., 0], i[..., 1], i[..., 2]
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

    def L(a, b, t):
        return a + (b - a) * t

    c = lambda dx, dy, dz: _hash(x + dx, y + dy, z + dz, seed)
    return L(
        L(L(c(0, 0, 0), c(1, 0, 0), fx), L(c(0, 1, 0), c(1, 1, 0), fx), fy),
        L(L(c(0, 0, 1), c(1, 0, 1), fx), L(c(0, 1, 1), c(1, 1, 1), fx), fy),
        fz,
    )


def fbm(p, octaves=4, seed=0, gain=0.5, lac=2.03):
    """several layers of vnoise, 0..1; multiply p to make the pattern finer"""
    p = np.asarray(p, np.float32)
    a = 1.0
    s = 0
    t = 0
    for o in range(octaves):
        s = s + a * vnoise(p, seed + o * 17)
        t += a
        a *= gain
        p = p * lac + 13.7
    return s / t  # 0..1


def smoothstep(a, b, x):
    """0 at a, 1 at b, smooth in between; swap a and b to fall instead of rise"""
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- meshes
def mesh_np(name, verts, faces, mat=None, smooth=True, colors=None, attrs=None, link=True, mat_idx=None):
    """mesh from arrays. faces: int array (M,3|4) or a list of such arrays; colors: one per point (attribute 'Col');
    attrs: more values per point for shaders, e.g. {'mask': (n,3) array}"""
    verts = np.asarray(verts, np.float32).reshape(-1, 3)
    if isinstance(faces, np.ndarray):
        faces = [faces]
    faces = [np.asarray(f, np.int32) for f in faces if len(f)]
    loops = np.concatenate([f.ravel() for f in faces])
    tot = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in faces])
    start = np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co', verts.ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set('vertex_index', loops)
    me.polygons.add(len(tot))
    me.polygons.foreach_set('loop_start', start)
    me.polygons.foreach_set('use_smooth', np.full(len(tot), bool(smooth)))
    if mat_idx is not None:
        me.polygons.foreach_set('material_index', np.asarray(mat_idx, np.int32))
    me.update(calc_edges=True)
    if colors is not None:
        c = np.asarray(colors, np.float32)
        if c.shape[1] == 3:
            c = np.concatenate([c, np.ones((len(c), 1), np.float32)], 1)
        a = me.color_attributes.new(name='Col', type='FLOAT_COLOR', domain='POINT')
        a.data.foreach_set('color', c.ravel())
    if attrs:
        for k, v in attrs.items():
            v = np.asarray(v, np.float32)
            if v.ndim == 1:
                a = me.attributes.new(k, 'FLOAT', 'POINT')
                a.data.foreach_set('value', v)
            else:
                a = me.attributes.new(k, 'FLOAT_VECTOR', 'POINT')
                a.data.foreach_set('vector', v.ravel())
    if mat is not None:
        for m in (mat if isinstance(mat, (list, tuple)) else [mat]):
            me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    if link:
        bpy.context.scene.collection.objects.link(ob)
    return ob


class MB:
    """accumulates many small pieces into one mesh (with point colours)"""

    def __init__(s):
        s.v = []
        s.q = []
        s.t = []
        s.c = []
        s.n = 0

    def add(s, v, quads=None, tris=None, col=(1, 1, 1)):
        """raw points and faces; col is one colour or one per point"""
        v = np.asarray(v, np.float32).reshape(-1, 3)
        s.v.append(v)
        c = np.asarray(col, np.float32)
        if c.ndim == 1:
            c = np.tile(c[:3], (len(v), 1))
        s.c.append(c[:, :3])
        if quads is not None and len(quads):
            s.q.append(np.asarray(quads, np.int32) + s.n)
        if tris is not None and len(tris):
            s.t.append(np.asarray(tris, np.int32) + s.n)
        s.n += len(v)

    def xform(s, M):
        """move, turn or scale everything added so far by a 4x4 matrix (see TRS)"""
        M = np.array(M, np.float32)
        s.v = [v @ M[:3, :3].T + M[:3, 3] for v in s.v]

    def obj(s, name, mat=None, smooth=True, link=True):
        """finish: everything added becomes one object"""
        f = []
        if s.q:
            f.append(np.concatenate(s.q))
        if s.t:
            f.append(np.concatenate(s.t))
        return mesh_np(name, np.concatenate(s.v), f, mat, smooth, np.concatenate(s.c), link=link)

    # primitives ------------------------------------------------------
    def tube(s, pts, rad, n=8, col=(1, 1, 1), cap=True):
        """round bar along points; rad and col can be one value or one per point"""
        pts = np.asarray(pts, np.float32)
        m = len(pts)
        rad = np.broadcast_to(np.asarray(rad, np.float32), (m,))
        t = np.gradient(pts, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        ref = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0, 0])
        u = np.cross(ref, t[0])
        u /= np.linalg.norm(u)
        V = []
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        for i in range(m):
            u = u - t[i] * np.dot(u, t[i])
            u /= np.linalg.norm(u) + 1e-9
            w = np.cross(t[i], u)
            V.append(pts[i] + rad[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
        V = np.concatenate(V)
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing='ij')
        i = i.ravel()
        j = j.ravel()
        k = (j + 1) % n
        q = np.stack([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j], 1)
        tr = []
        if cap:
            V = np.concatenate([V, pts[:1], pts[-1:]])
            jj = np.arange(n)
            kk = (jj + 1) % n
            tr = np.concatenate(
                [np.stack([np.full(n, m * n), kk, jj], 1), np.stack([np.full(n, m * n + 1), (m - 1) * n + jj, (m - 1) * n + kk], 1)]
            )
        if np.ndim(col) == 2:
            col = np.concatenate(
                [np.repeat(np.asarray(col), n, 0), np.asarray(col)[[0, -1]]] if cap else [np.repeat(np.asarray(col), n, 0)]
            )
        s.add(V, q, tr, col)

    def box(s, c, size, rot=None, col=(1, 1, 1), bev=0.0):
        """box with chamfered edges"""
        h = np.asarray(size, np.float32) / 2
        b = min(bev, *(h * 0.9)) if bev else 0
        c = np.asarray(c, np.float32)
        if not b:
            v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], np.float32) * h
            q = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
            t = []
        else:
            v = []
            idx = {}
            for sz in (-1, 1):
                for sy in (-1, 1):
                    for sx in (-1, 1):
                        for ax in range(3):
                            p = np.array([sx, sy, sz], np.float32) * (h - b)
                            p[ax] = [sx, sy, sz][ax] * h[ax]
                            idx[(sx, sy, sz, ax)] = len(v)
                            v.append(p)
            v = np.array(v)
            q = []
            t = []
            for ax in range(3):
                o = [a for a in range(3) if a != ax]
                for sg in (-1, 1):
                    f = []
                    for a, b2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        k = [0, 0, 0]
                        k[ax] = sg
                        k[o[0]] = a
                        k[o[1]] = b2
                        f.append(idx[(k[0], k[1], k[2], ax)])
                    q.append(f)
                for a in (-1, 1):
                    for b2 in (-1, 1):
                        k0 = [0, 0, 0]
                        k0[o[0]] = a
                        k0[o[1]] = b2
                        k1 = list(k0)
                        k0[ax] = -1
                        k1[ax] = 1
                        q.append([idx[(*k0, o[0])], idx[(*k1, o[0])], idx[(*k1, o[1])], idx[(*k0, o[1])]])
            for sz in (-1, 1):
                for sy in (-1, 1):
                    for sx in (-1, 1):
                        t.append([idx[(sx, sy, sz, 0)], idx[(sx, sy, sz, 1)], idx[(sx, sy, sz, 2)]])
        if rot is not None:
            v = v @ np.array(Euler(rot).to_matrix(), np.float32).T
        s.add(v + c, q, t if len(t) else None, col)

    def beam(s, a, b, w, h=None, col=(1, 1, 1), bev=0.0, roll=0.0):
        """box between two points"""
        a = Vector(a)
        b = Vector(b)
        d = b - a
        q = d.to_track_quat('X', 'Z') @ Euler((roll, 0, 0)).to_quaternion()
        s.box((a + b) / 2, (d.length, w, h or w), q.to_euler(), col, bev)

    def lathe(s, prof, n=24, M=None, col=(1, 1, 1), ripple=None):
        """turned shape (pots, domes, columns); prof: list of (radius, z)"""
        prof = np.asarray(prof, np.float32)
        m = len(prof)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = np.repeat(prof[:, :1], n, 1)
        if ripple is not None:
            r = r * ripple(np.repeat(prof[:, 1:2], n, 1), np.tile(a, (m, 1)))
        V = np.stack([r * np.cos(a), r * np.sin(a), np.repeat(prof[:, 1:2], n, 1)], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing='ij')
        i = i.ravel()
        j = j.ravel()
        k = (j + 1) % n
        q = np.stack([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j], 1)
        if M is not None:
            M = np.array(M, np.float32)
            V = V @ M[:3, :3].T + M[:3, 3]
        s.add(V, q, None, col)

    def sheet(s, P, col=(1, 1, 1)):
        """surface through a grid of points, P: (a,b,3)"""
        a, b, _ = P.shape
        i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing='ij')
        i = i.ravel()
        j = j.ravel()
        q = np.stack([i * b + j, (i + 1) * b + j, (i + 1) * b + j + 1, i * b + j + 1], 1)
        c = np.asarray(col, np.float32)
        s.add(P.reshape(-1, 3), q, None, c.reshape(-1, c.shape[-1]) if c.ndim == 3 else c)


def _spaced(lo, fine0, fine1, hi, step, grow):
    """numbers from lo to hi: step apart between fine0 and fine1, further and further apart outside"""
    up, down = [], []
    d, q = step, fine1
    while q < hi:
        up.append(q)
        d *= grow
        q += d
    d, q = step, fine0 - step
    while q > lo:
        down.append(q)
        d *= grow
        q -= d
    return np.concatenate([np.array([lo] + down[::-1]), np.arange(fine0, fine1, step), np.array(up + [hi])]).astype(np.float32)


def terrain(name, height, mat, mask=None, x=(-1300, -15, 16, 1300), y=(-20, -9, 27, 1200), step=0.075, grow=1.09):
    """ground from a function height(x, y).

    x and y are (start, fine from, fine to, end): points are step metres apart in the fine part, where the camera looks
    closely, and wider apart outside it. mask(x, y) -> (n, 3) values for the material, stored as attribute 'mask';
    the first of them (a path, 0..1) also shows as a lighter track in the clay stages of the video.
    """
    X, Y = np.meshgrid(_spaced(*x, step, grow), _spaced(*y, step, grow), indexing='ij')
    n0, n1 = X.shape
    i, j = (q.ravel() for q in np.meshgrid(np.arange(n0 - 1), np.arange(n1 - 1), indexing='ij'))
    quads = np.stack([i * n1 + j, (i + 1) * n1 + j, (i + 1) * n1 + j + 1, i * n1 + j + 1], 1)
    X, Y = X.ravel(), Y.ravel()
    return mesh_np(name, np.stack([X, Y, height(X, Y)], 1), quads, mat, attrs={'mask': mask(X, Y)} if mask else None)


def TRS(t=(0, 0, 0), r=(0, 0, 0), s=1.0):
    """4x4 matrix from position, Euler angles in radians, and scale"""
    sc = (s, s, s) if np.isscalar(s) else s
    return Matrix.LocRotScale(Vector(t), Euler(r), Vector(sc))


# ---------------------------------------------------------------- SDF modelling
class SDF:
    """soft modelling: shapes that melt into each other, turned into a mesh by marching cubes.

    op='u' adds, op='s' cuts away; k is how far (in metres) a shape blends into the ones before it.
    Every point takes the colour of the shape it belongs to.
    """

    def __init__(s):
        s.p = []

    def add(s, fn, lo, hi, col=(1, 1, 1), k=0.03, op='u'):
        """any shape: fn(points) -> distance to its surface (negative inside), and its bounding box"""
        s.p.append((fn, np.asarray(lo, np.float32), np.asarray(hi, np.float32), np.asarray(col[:3], np.float32), k, op))
        return s

    def ell(s, c, r, col=(1, 1, 1), k=0.03, rot=None, op='u'):
        """ellipsoid: centre, radii"""
        c = np.asarray(c, np.float32)
        r = np.asarray(r, np.float32)
        M = np.array(Euler(rot).to_matrix(), np.float32) if rot is not None else None

        def f(P):
            q = P - c
            if M is not None:
                q = q @ M
            k0 = np.linalg.norm(q / r, axis=1)
            k1 = np.linalg.norm(q / (r * r), axis=1) + 1e-9
            return k0 * (k0 - 1) / k1

        m = float(r.max())
        return s.add(f, c - m, c + m, col, k, op)

    def cap(s, a, b, ra, rb=None, col=(1, 1, 1), k=0.03, flat=None, op='u'):
        """capsule from a to b with radius ra to rb; flat squashes it per axis"""
        a = np.asarray(a, np.float32)
        b = np.asarray(b, np.float32)
        rb = ra if rb is None else rb
        sc = np.asarray(flat if flat is not None else (1, 1, 1), np.float32)

        def f(P):
            p = (P - a) / sc
            d = (b - a) / sc
            h = np.clip(p @ d / (d @ d + 1e-9), 0, 1)
            return (np.linalg.norm(p - h[:, None] * d, axis=1) - (ra + (rb - ra) * h)) * sc.min()

        m = max(ra, rb) * float(sc.max())
        return s.add(f, np.minimum(a, b) - m, np.maximum(a, b) + m, col, k, op)

    def chain(s, pts, rad, col=(1, 1, 1), k=0.03, **kw):
        """capsules through a list of points: arms, legs, branches"""
        for i in range(len(pts) - 1):
            s.cap(pts[i], pts[i + 1], rad[i], rad[i + 1], col, k, **kw)
        return s

    def box(s, c, half, rad=0.02, col=(1, 1, 1), k=0.02, rot=None, op='u'):
        """box with rounded edges: centre, half sizes"""
        c = np.asarray(c, np.float32)
        h = np.asarray(half, np.float32) - rad
        M = np.array(Euler(rot).to_matrix(), np.float32) if rot is not None else None

        def f(P):
            q = P - c
            if M is not None:
                q = q @ M
            q = np.abs(q) - h
            return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - rad

        m = float(np.linalg.norm(half)) if rot is not None else np.asarray(half, np.float32)
        return s.add(f, c - m, c + m, col, k, op)

    def fn(s, f, lo, hi, col=(1, 1, 1), k=0.03, op='u'):
        """same as add, with the usual argument order"""
        return s.add(f, lo, hi, col, k, op)

    def field(s, P):
        """distance of points to the whole shape"""
        d = None
        for fn, lo, hi, col, k, op in s.p:
            e = fn(P)
            if d is None:
                d = e
                continue
            if op == 'u':
                if k > 0:
                    h = np.maximum(k - np.abs(d - e), 0) / k
                    d = np.minimum(d, e) - h * h * k * 0.25
                else:
                    d = np.minimum(d, e)
            else:
                e = -e
                h = np.maximum(k - np.abs(d - e), 0) / max(k, 1e-6)
                d = np.maximum(d, e) + h * h * k * 0.25
        return d

    def arrays(s, res=0.02, disp=None):
        """points and triangles; res is the voxel size"""
        u = [p for p in s.p if p[5] == 'u']
        lo = np.min([p[1] for p in u], 0) - res * 3
        hi = np.max([p[2] for p in u], 0) + res * 3
        n = np.ceil((hi - lo) / res).astype(int) + 1
        ax = [lo[i] + np.arange(n[i], dtype=np.float32) * res for i in range(3)]
        D = np.empty(n, np.float32)
        step = max(1, int(1.2e6 // (n[1] * n[2])))
        for i in range(0, n[0], step):
            X, Y, Z = np.meshgrid(ax[0][i : i + step], ax[1], ax[2], indexing='ij')
            P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1).astype(np.float32)
            d = s.field(P)
            if disp is not None:
                d = d + disp(P)
            D[i : i + step] = d.reshape(X.shape)
        v, f, _, _ = marching_cubes(D, 0.0, spacing=(res,) * 3)
        v = v.astype(np.float32) + lo
        return v, f[:, ::-1].astype(np.int32)

    def colors(s, v):
        """colour of the nearest shape for every point"""
        best = np.full(len(v), 1e9, np.float32)
        C = np.zeros((len(v), 3), np.float32)
        for fn, lo, hi, col, k, op in s.p:
            if op != 'u':
                continue
            d = np.abs(fn(v))
            m = d < best
            best[m] = d[m]
            C[m] = col
        return C

    def obj(s, name, res=0.02, mat=None, disp=None, paint=None, link=True):
        """finish: one object. res = voxel size in metres (0.012 for people, 0.04 for walls), disp(points) adds bumps,
        paint(points, colours) recolours"""
        v, f = s.arrays(res, disp)
        c = s.colors(v)
        if paint is not None:
            c = paint(v, c)
        return mesh_np(name, v, f, mat, True, c, link=link)


# ---------------------------------------------------------------- shader helper
class NB:
    """a short way to write shader nodes: s.noise(s.pos(), 3) instead of ten lines of node code.

    Every method returns a socket that can be passed to the next one; plain numbers and colours work too.
    """

    def __init__(s, tree):
        s.t = tree

    def n(s, ty, **kw):
        """any node by its Blender name"""
        nd = s.t.nodes.new(ty)
        for k, v in kw.items():
            setattr(nd, k, v)
        return nd

    def set(s, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        else:
            try:
                sock.default_value = v
            except Exception:
                sock.default_value = v[0] if hasattr(v, '__len__') else (v, v, v, 1.0) if len(sock.default_value) == 4 else (v, v, v)

    def obj(s):
        """position in the object's own space"""
        return s.n('ShaderNodeTexCoord').outputs['Object']

    def gen(s):
        """position from 0 to 1 across the object"""
        return s.n('ShaderNodeTexCoord').outputs['Generated']

    def pos(s):
        """position in the scene"""
        return s.n('ShaderNodeNewGeometry').outputs['Position']

    def map(s, v, scale=(1, 1, 1), loc=(0, 0, 0), rot=(0, 0, 0)):
        """stretch, move or turn a position before it goes into a pattern"""
        m = s.n('ShaderNodeMapping')
        s.set(m.inputs['Vector'], v)
        m.inputs['Scale'].default_value = scale
        m.inputs['Location'].default_value = loc
        m.inputs['Rotation'].default_value = rot
        return m.outputs[0]

    def noise(s, v, scale=5, detail=4, rough=0.55, dist=0.0, out='Fac'):
        """soft noise, 0..1"""
        m = s.n('ShaderNodeTexNoise')
        s.set(m.inputs['Vector'], v)
        s.set(m.inputs['Scale'], scale)
        m.inputs['Detail'].default_value = detail
        m.inputs['Roughness'].default_value = rough
        m.inputs['Distortion'].default_value = dist
        return m.outputs[0] if out == 'Fac' else m.outputs[1]

    def voro(s, v, scale=5, feature='F1', out=0, rnd=1.0):
        """cells: stones, cracks"""
        m = s.n('ShaderNodeTexVoronoi', feature=feature)
        s.set(m.inputs['Vector'], v)
        s.set(m.inputs['Scale'], scale)
        m.inputs['Randomness'].default_value = rnd
        return m.outputs[out]

    def ramp(s, f, stops, interp='LINEAR'):
        """remap a value: stops = [(input, value or colour), ...]"""
        r = s.n('ShaderNodeValToRGB')
        cr = r.color_ramp
        cr.interpolation = interp
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (p, c) in zip(cr.elements, stops):
            e.position = p
            e.color = c if hasattr(c, '__len__') else (c, c, c, 1)
        s.set(r.inputs[0], f)
        return r.outputs[0]

    def mix(s, f, a, b, blend='MIX'):
        """blend two colours by f"""
        m = s.n('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        s.set(m.inputs[0], f)
        s.set(m.inputs[6], a)
        s.set(m.inputs[7], b)
        return m.outputs[2]

    def math(s, op, a, b=None, c=None, clamp=False):
        """op: ADD, SUBTRACT, MULTIPLY, LESS_THAN, ..."""
        m = s.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        s.set(m.inputs[0], a)
        if b is not None:
            s.set(m.inputs[1], b)
        if c is not None:
            s.set(m.inputs[2], c)
        return m.outputs[0]

    def sep(s, v):
        """x, y, z of a vector"""
        m = s.n('ShaderNodeSeparateXYZ')
        s.set(m.inputs[0], v)
        return m.outputs

    def comb(s, x, y, z):
        m = s.n('ShaderNodeCombineXYZ')
        s.set(m.inputs[0], x)
        s.set(m.inputs[1], y)
        s.set(m.inputs[2], z)
        return m.outputs[0]

    def attr(s, name, out='Color'):
        """value stored on the mesh; 'Col' holds the colours given to MB and SDF"""
        return s.n('ShaderNodeAttribute', attribute_name=name).outputs[out]

    def rand(s):
        """random number per object"""
        return s.n('ShaderNodeObjectInfo').outputs['Random']

    def island(s):
        """random number per loose piece: per leaf, per tile"""
        return s.n('ShaderNodeNewGeometry').outputs['Random Per Island']

    def hsv(s, c, h=0.5, sat=1.0, val=1.0):
        m = s.n('ShaderNodeHueSaturation')
        s.set(m.inputs['Color'], c)
        s.set(m.inputs['Hue'], h)
        s.set(m.inputs['Saturation'], sat)
        s.set(m.inputs['Value'], val)
        return m.outputs[0]

    def bump(s, h, strength=0.5, dist=0.02, normal=None):
        """small relief without extra geometry; dist = its depth in metres"""
        m = s.n('ShaderNodeBump')
        s.set(m.inputs['Height'], h)
        m.inputs['Strength'].default_value = strength
        m.inputs['Distance'].default_value = dist
        if normal is not None:
            s.set(m.inputs['Normal'], normal)
        return m.outputs[0]

    def bsdf(s, col, rough=0.8, normal=None, spec=0.3, metal=0.0, coat=0.0):
        """ordinary surface: colour, roughness, relief, shine"""
        p = s.n('ShaderNodeBsdfPrincipled')
        s.set(p.inputs['Base Color'], col)
        s.set(p.inputs['Roughness'], rough)
        s.set(p.inputs['Specular IOR Level'], spec)
        s.set(p.inputs['Metallic'], metal)
        s.set(p.inputs['Coat Weight'], coat)
        if normal is not None:
            s.set(p.inputs['Normal'], normal)
        return p.outputs[0]

    def trans(s, col, normal=None):
        """light shining through: leaves, cloth, paper"""
        p = s.n('ShaderNodeBsdfTranslucent')
        s.set(p.inputs[0], col)
        return p.outputs[0]

    def addsh(s, a, b):
        """two shaders on top of each other"""
        p = s.n('ShaderNodeAddShader')
        s.set(p.inputs[0], a)
        s.set(p.inputs[1], b)
        return p.outputs[0]

    def mixsh(s, f, a, b):
        """blend two shaders by f"""
        p = s.n('ShaderNodeMixShader')
        s.set(p.inputs[0], f)
        s.set(p.inputs[1], a)
        s.set(p.inputs[2], b)
        return p.outputs[0]

    def out(s, sh, disp=None):
        o = s.n('ShaderNodeOutputMaterial')
        s.t.links.new(sh, o.inputs['Surface'])


_M = {}


def material(name, build):
    """build(NB) returns the shader; asking again for the same name gives back the same material"""
    if name in _M:
        return _M[name]
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    m.node_tree.nodes.clear()
    b = NB(m.node_tree)
    b.out(build(b))
    _M[name] = m
    return m


# ---------------------------------------------------------------- instancing
def scatter(name, pts, rots, scl, objs, idx=None):
    """copies of objs on points, cheap even by the ten thousand. rots: (n,3) Euler angles; scl: (n,) or (n,3)"""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    if n == 0:
        return None
    col = bpy.data.collections.new(name + '_src')
    for i, o in enumerate(objs):
        for c in list(o.users_collection):
            c.objects.unlink(o)
        o.name = f'{name}_src_{i:03d}'
        col.objects.link(o)
    scl = np.asarray(scl, np.float32)
    if scl.ndim == 1:
        scl = np.repeat(scl[:, None], 3, 1)
    idx = R.integers(0, len(objs), n) if idx is None else np.asarray(idx)
    me = bpy.data.meshes.new(name)
    me.vertices.add(n)
    me.vertices.foreach_set('co', pts.ravel())
    a = me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set('vector', np.asarray(rots, np.float32).ravel())
    a = me.attributes.new('scl', 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set('vector', scl.ravel())
    a = me.attributes.new('idx', 'INT', 'POINT')
    a.data.foreach_set('value', idx.astype(np.int32))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    L = ng.links
    gi = N.new('NodeGroupInput')
    go = N.new('NodeGroupOutput')
    ip = N.new('GeometryNodeInstanceOnPoints')
    ci = N.new('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = col
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True

    def na(nm, ty):
        x = N.new('GeometryNodeInputNamedAttribute')
        x.data_type = ty
        x.inputs['Name'].default_value = nm
        return [o for o in x.outputs if o.enabled and o.name == 'Attribute'][0]

    e2r = N.new('FunctionNodeEulerToRotation')
    L.new(na('rot', 'FLOAT_VECTOR'), e2r.inputs[0])
    L.new(gi.outputs[0], ip.inputs['Points'])
    L.new(ci.outputs[0], ip.inputs['Instance'])
    ip.inputs['Pick Instance'].default_value = True
    L.new(na('idx', 'INT'), ip.inputs['Instance Index'])
    L.new(e2r.outputs[0], ip.inputs['Rotation'])
    L.new(na('scl', 'FLOAT_VECTOR'), ip.inputs['Scale'])
    L.new(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new('GN', 'NODES')
    md.node_group = ng
    return ob


def place(ob, t=(0, 0, 0), rz=0.0, s=1.0, r=None):
    """move, turn (rz around the vertical, or r = three Euler angles) and scale one object or a list of them"""
    for o in ob if isinstance(ob, (list, tuple)) else [ob]:
        if o is not None:
            o.matrix_world = TRS(t, r if r is not None else (0, 0, rz), s) @ o.matrix_world
    return ob


def clone(obs):
    """copies that share the mesh, so a second house or tree costs no memory; place them, or they stand at the origin"""
    out = []
    for o in obs:
        if o is not None:
            out.append(o.copy())
            bpy.context.scene.collection.objects.link(out[-1])
    return out


def text(name, words, size=0.3, mat=None, depth=0.01, font='Mukta-Medium.ttf'):
    """raised letters for signs, centred, standing up and facing -y (Latin letters)"""
    c = bpy.data.curves.new(name, 'FONT')
    c.body, c.size, c.extrude, c.align_x = words, size, depth, 'CENTER'
    c.font = bpy.data.fonts.load(font if os.path.exists(font) else os.path.join(KIT, 'fonts', font), check_existing=True)
    o = bpy.data.objects.new(name, c)
    me = bpy.data.meshes.new_from_object(o)
    bpy.data.objects.remove(o)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    me.materials.clear()
    me.materials.append(mat or material('sign letters', lambda s: s.bsdf(srgb('#F4EBDD'), 0.6)))
    return place(o, r=(math.pi / 2, 0, 0))


def norm(v):
    """unit vectors"""
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def lamp(name, at, watts, colour='#FFC27A', size=0.08):
    """a small round light: a lantern, a bulb, a window glow; it shines only in the finished picture, not in the clay stages"""
    d = bpy.data.lights.new(name, 'POINT')
    d.energy, d.color, d.shadow_soft_size = watts, srgb(colour)[:3], size
    o = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    o.location = at
    return o

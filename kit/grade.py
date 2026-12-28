"""Turns the raw render into the finished picture: sky, clouds, mist, smoke, birds, glow and tone.

  python kit/grade.py <project> [--scale S] [--src file.exr] [--out picture.png]

All colours in plan.LOOK are written the way they should look on screen. Look.screen() works out the light
value that lands on that colour after the tone curve, so a sky painted '#8FBDE0' really comes out '#8FBDE0'.
"""

import argparse
import math
import os

import cv2
import numpy as np

CLEAR_DAY = dict(
    exposure=1.25,
    tone=0.72,
    saturation=1.06,
    contrast=0.12,
    vignette=0.08,
    sky=[(-4, '#D6E6F0'), (0, '#D9E8F2'), (8, '#A8CFEA'), (20, '#69AEDD'), (40, '#3A87C8')],  # (degrees above the horizon, colour)
    glow=dict(az=0, width=30, height=8, colour='#FFE9C0', amount=0.0),  # brighter patch of sky around the sun
    clouds=[],  # (degrees to the right of +y, degrees above the horizon, width, height)
    cloud_colours=('#B4C0CC', '#E6ECF1', '#FFFFFF'),  # shaded, middle, lit
    cloud_seed=5,
    wisps=dict(amount=0.25, colour='#FFFFFF'),  # thin high streaks
    mist=dict(density=0.0012, near=15, sun_side=None, far_side=None, az=0, width=34),  # None = the colour of the sky at the horizon
    smoke=[],
    birds=[],
    bird_colour='#4A4654',
    plain=('#DCE1E6', '#F9E9D2'),
)


# ---------------------------------------------------------------- small helpers
def lin(h):
    """screen colour '#RRGGBB' -> linear light"""
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def curve(x):
    """film-like tone curve"""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _hash(ix, iy, s):
    h = (ix * 374761393 + iy * 668265263 + s * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(np.float32) / 0xFFFFFF


def _value_noise(x, y, s):
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(ix, iy, s), _hash(ix + 1, iy, s)
    c, d = _hash(ix, iy + 1, s), _hash(ix + 1, iy + 1, s)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


def fbm2(x, y, octaves, seed, gain=0.52):
    t, n, a = 0, 0, 1.0
    for i in range(octaves):
        t = t + a * _value_noise(x, y, seed + i * 7)
        n += a
        a *= gain
        x, y = x * 2.03 + 5.1, y * 2.03 + 9.7
    return t / n


def read(path):
    """rgb, alpha and mist from a render (.exr) or a saved array (.npy)"""
    if path.endswith('.npy'):
        a = np.load(path)
        return a[..., :3].copy(), np.clip(a[..., 3], 0, 1), np.clip(a[..., 4], 0, 1)
    import OpenEXR

    ch = {}
    for p in OpenEXR.File(path, separate_channels=True).parts:
        ch.update(p.channels)
    get = lambda s: ch[[n for n in ch if n.endswith(s)][0]].pixels.astype(np.float32)
    rgb = np.stack([get('Combined.R'), get('Combined.G'), get('Combined.B')], -1)
    return rgb, np.clip(get('Combined.A'), 0, 1), np.clip(get('Mist.Z'), 0, 1)


# ---------------------------------------------------------------- things painted in 2D, shared with the film
def smoke_alpha(X, Y, s, shift=0.0):
    """opacity of a wisp rising from (s['x'], s['y']); X, Y are 0..1 across the picture, shift moves it in time"""
    t = np.clip((s['y'] - Y) / s.get('height', 0.30), 0, 1)
    warp = (fbm2(X * 11 + 2, Y * 9 - 1.5 - shift * 1.3, 4, 301, 0.5) - 0.5) * 0.040 * t**0.9
    path = s['x'] + 0.016 * t + 0.060 * t**2 + 0.0065 * np.sin(t * 10 + 0.4 + shift * 1.6) * t**0.7
    g = np.random.default_rng(s.get('seed', 12))
    a = np.zeros(X.shape, np.float32)
    for _ in range(16):  # sixteen thin strands that drift apart
        o, ph, fq = g.normal(0, 1), g.uniform(0, 6.28), g.uniform(6, 15)
        c = path + o * (0.0012 + 0.0135 * t**1.1) + 0.0045 * np.sin(t * fq + ph + shift * 2.2) * t**0.8
        w = 0.0011 + 0.0052 * t**0.9 * g.uniform(0.6, 1.4)
        a += np.exp(-(((X + warp - c) / w) ** 2)) * (0.0011 / w) ** 0.45 * g.uniform(0.5, 1.0)
    a = (1 - np.exp(-a * 0.52)) * ss(0, 0.05, t) * (1 - t) ** 1.35
    a = a * (0.72 + 0.40 * fbm2(X * 30, Y * 18 + 3 - shift * 1.8, 4, 201, 0.55)) * s.get('amount', 0.62)
    return np.clip(a, 0, 0.42)


def bird_layer(shape, birds, place, unit, left=0.0):
    """white-on-black mask of gliding birds. birds: (x, y, size, wing lift, tilt) with x, y in 0..1;
    place maps x, y to pixels; left = seconds until they reach those spots (0 for a still picture)"""
    lay = np.zeros(shape, np.uint8)
    for i, (bx, by, z, lift, tilt) in enumerate(birds):
        x = bx - left * 0.0125 * (0.8 + 0.3 * z)
        y = by + left * 0.0016 + 0.003 * math.sin(left * 1.1)
        if left > 0:
            lift = lift + 0.55 * math.sin(left * (7.5 + i * 0.55))
        x0, y0 = place(x, y)
        w = 9.5 * z * unit
        t = np.linspace(-1, 1, 15)
        wing = -(np.abs(t) ** 0.7) * (0.30 + 0.45 * lift) + (t**2) * 0.42
        p = np.stack([x0 + t * w * math.cos(tilt), y0 + wing * w + t * w * math.sin(tilt)], 1)
        for j in range(14):
            th = max(1, int(round((2.0 - 1.3 * abs(t[j])) * z * unit)))
            a, b = (tuple(int(v * 16) for v in p[q]) for q in (j, j + 1))
            cv2.line(lay, a, b, 255, th, cv2.LINE_AA, 4)
    return lay


# ---------------------------------------------------------------- the look
class Look:
    def __init__(self, plan, W=None, H=None, border=None):
        odd = set(plan.LOOK) - set(CLEAR_DAY)
        if odd:
            raise SystemExit(f'plan.LOOK: unknown {sorted(odd)}; it can have {sorted(CLEAR_DAY)}')
        mine = plan.LOOK
        self.plan, self.L = plan, {k: {**v, **mine.get(k, {})} if isinstance(v, dict) else mine.get(k, v) for k, v in CLEAR_DAY.items()}
        self.W, self.H = W or plan.W, H or plan.H
        x0, x1, y0, y1 = border or (0, 1, 0, 1)
        self.border, self.full = (x0, x1, y0, y1), self.W / (x1 - x0)
        asp = plan.H / plan.W
        cam = plan.CAMERA
        f = np.array(cam['look'], float) - np.array(cam['pos'], float)
        f /= np.linalg.norm(f)
        r = np.cross(f, (0, 0, 1))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.k = 36 / cam['lens'] / 2
        self.xx = (x0 + (np.arange(self.W) + 0.5) / self.W * (x1 - x0)) * 2 - 1
        self.yy = ((y1 - (np.arange(self.H) + 0.5) / self.H * (y1 - y0)) * 2 - 1) * asp
        self.asp = asp
        D = f + r * (self.xx[None, :, None] * self.k) + u * (self.yy[:, None, None] * self.k)
        D = (D / np.linalg.norm(D, axis=-1, keepdims=True)).astype(np.float32)
        self.elev = np.degrees(np.arcsin(D[..., 2]))
        self.azim = np.degrees(np.arctan2(D[..., 0], D[..., 1]))

    def screen(self, h):
        """the light value that shows up as screen colour h"""
        y = np.minimum(lin(h), 0.97)
        A, B = 2.51 - 2.43 * y, 0.03 - 0.59 * y
        return ((-B + np.sqrt(B * B + 4 * A * 0.14 * y)) / (2 * A) / self.L['tone']).astype(np.float32)

    def _mist_colour(self, side):
        """'#RRGGBB' as on screen, three light values, or None: then distance fades into the sky at the horizon"""
        c, L = self.L['mist'][side], self.L
        if c is None:
            e, g = [q[0] for q in L['sky']], L['glow']
            c = np.stack([self.screen(q[1]) for q in L['sky']])
            c = np.array([np.interp(0.0, e, c[:, i]) for i in range(3)], np.float32)
            return c * (1 - g['amount']) + self.screen(g['colour']) * g['amount'] if side == 'sun_side' else c
        return self.screen(c) if isinstance(c, str) else np.array(c, np.float32) / L['tone']

    # ------------------------------------------------------------ sky
    def painted_sky(self):
        L, elev, azim, col = self.L, self.elev, self.azim, self.screen
        e = np.array([q[0] for q in L['sky']], np.float32)
        c = np.stack([col(q[1]) for q in L['sky']])
        sky = np.stack([np.interp(elev, e, c[:, i]) for i in range(3)], -1).astype(np.float32)
        g = L['glow']
        gl = np.exp(-(((azim - g['az']) / g['width']) ** 2)) * np.exp(-np.clip(elev, 0, 90) / g['height'])
        sky = sky * (1 - g['amount'] * gl[..., None]) + col(g['colour']) * g['amount'] * gl[..., None]
        if hasattr(self.plan, 'paint_sky'):  # stars, a moon, a rainbow: paint_sky(sky, look) returns the changed sky
            sky = self.plan.paint_sky(sky, self).astype(np.float32)
        rows = np.where(elev.max(1) > -0.5)[0]
        if len(rows) and rows.max() > 3:
            sky = self._clouds(sky, rows.max() + 1)
        return sky

    def _clouds(self, sky, h1):
        """each cloud is a pile of puffs: their thickness gives soft edges, its slope gives light and shade"""
        L, col = self.L, self.screen
        rs = np.random.default_rng(L['cloud_seed'])
        a, e = self.azim[:h1], self.elev[:h1]
        X = a + (fbm2(a * 0.55, e * 0.55, 5, 11) - 0.5) * 1.9
        Y = e + (fbm2(a * 0.55 + 40, e * 0.55 + 9, 5, 23) - 0.5) * 1.5
        deg = np.degrees(math.atan(self.k)) * 2 / self.full  # degrees per pixel, near enough
        fine, wisp = fbm2(a * 1.5 + 9, e * 2.2, 5, 61, 0.58), fbm2(a * 0.42 + 3, e * 1.15 + 8, 5, 83, 0.55)
        dark, mid, light = (col(q) for q in L['cloud_colours'])
        light = light * 1.05
        blur = lambda im, s: cv2.GaussianBlur(im, (0, 0), s)
        for cx, cy, w, h in L['clouds']:
            T = np.zeros(a.shape, np.float32)
            for _ in range(46):
                t = np.clip(rs.normal(0, 0.46), -1.1, 1.1)
                top = max(0.0, 1 - abs(t) ** 1.6)
                px = cx + t * w * 0.5
                r = h * rs.uniform(0.16, 0.44) * (0.5 + 0.7 * top)
                py = cy + rs.uniform(0, 1) ** 1.2 * h * 0.60 * top
                d2 = ((X - px) / (r * 1.35)) ** 2 + ((Y - py) / r) ** 2
                T = np.maximum(T, (r * np.sqrt(np.maximum(1 - d2, 0)) * (d2 < 1)).astype(np.float32))
            if T.max() <= 0:
                continue
            Ts = blur(T, max(0.16 / deg * (h / 2) ** 0.5, 0.8))
            Ts = np.maximum(Ts + (fine - 0.52) * 0.55 * h * ss(0, 0.25 * h, Ts), 0).astype(np.float32)
            sm = blur(Ts, max(0.10 / deg, 0.7))
            gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, scale=0.125) / deg
            gy = -cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=0.125) / deg
            nl = 1 / np.sqrt(gx * gx + gy * gy + 0.8)
            sh = (0.60 * gx - 0.55 * gy + 0.42) * nl
            up = np.clip((Y - cy) / (h * 0.75) + 0.25, 0, 1)
            lit = np.clip(sh * 0.62 + up * 0.42, 0, 1)[..., None]
            al = (1 - np.exp(-Ts / h * 5.2)) * ss(cy - h * 0.50, cy + h * 0.10, Y + (wisp - 0.5) * h * 0.5)
            c = np.where(lit < 0.5, dark + (mid - dark) * lit * 2, mid + (light - mid) * (lit * 2 - 1))
            far = np.clip((10 - cy) / 8, 0, 1) * 0.50 + 0.12
            m = np.clip(al * 0.93, 0, 1)[..., None]
            s0 = sky[:h1]
            c = c * (1 - far) + s0 * far
            sky[:h1] = s0 * (1 - m) + c * m
        st = ss(0.50, 0.80, fbm2(self.azim * 0.16 + 7, self.elev * 0.85 + self.azim * 0.05, 5, 55, 0.55))
        st = st * ss(7, 12, self.elev) * L['wisps']['amount']
        return sky * (1 - st[..., None]) + col(L['wisps']['colour']) * st[..., None]

    def plain_sky(self):
        """empty paper-like backdrop, for the build video"""
        a, b = (self.screen(q) for q in self.L['plain'])
        t = np.clip((self.yy[:, None] / self.asp * -0.5 + 0.5) / 0.34, 0, 1)[..., None] ** 1.2
        return np.broadcast_to(a * (1 - t) + b * t, (self.H, self.W, 3)).astype(np.float32)

    # ------------------------------------------------------------ everything together
    def finish(self, rgb, al, mist, sky='painted', haze=True, smoke=True, birds=True):
        """-> finished picture, uint8 RGB"""
        L, W, H, full = self.L, self.W, self.H, self.full
        x0, x1, y0, y1 = self.border
        back = self.painted_sky() if sky == 'painted' else self.plain_sky()
        # mist: thin near, soft far, warmer on the sun side
        m = L['mist']
        dist = mist * 1400
        hz = 1 - np.exp(-np.maximum(dist - m['near'], 0) * (m['density'] if haze else 0))
        hz = np.minimum(hz * 0.93, 0.55 + 0.33 * ss(200, 1200, dist))
        sd = np.exp(-(((self.azim - m['az']) / m['width']) ** 2))[..., None]
        hc = self._mist_colour('far_side') * (1 - sd) + self._mist_colour('sun_side') * sd
        fg = rgb * L['exposure']
        fg = fg * (1 - hz[..., None]) + hc * hz[..., None] * al[..., None]
        img = fg + back * (1 - al[..., None])
        if smoke and L['smoke']:
            sx, sy = (self.xx + 1) / 2, (1 - self.yy / self.asp) / 2
            Y, X = np.meshgrid(sy.astype(np.float32), sx.astype(np.float32), indexing='ij')
            for s in L['smoke']:
                a = smoke_alpha(X, Y, s)[..., None]
                img = img * (1 - a) + np.array([0.70, 0.69, 0.75], np.float32) / L['tone'] * a
        if birds and L['birds']:
            place = lambda x, y: ((x - x0) / (x1 - x0) * W, (y - (1 - y1)) / (y1 - y0) * H)
            lay = bird_layer((H, W), L['birds'], place, full / 1000)
            a = (lay.astype(np.float32) / 255 * 0.78 * (1 - al))[..., None]
            img = img * (1 - a) + self.screen(L['bird_colour']) * a
        # soft glow around bright areas
        blur = lambda im, s: cv2.GaussianBlur(im, (0, 0), full / 4 * s)
        big = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
        q = cv2.resize(np.minimum(img, 4), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        br = np.maximum(q - 0.95, 0)
        g = blur(br, 0.008) * 0.5 + blur(br, 0.03) * 0.5
        img = (img + big(g) * 0.30) * 0.96 + big(blur(q, 0.018)) * 0.04
        # tone curve, mostly per channel with a little brightness-only so that colours keep their hue
        x = img * L['tone']
        per = curve(x)
        Y = (x * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True)
        lum = x * (curve(Y) / np.maximum(Y, 1e-5))
        y = per * 0.74 + np.clip(lum, 0, 1.15) * 0.26
        s = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.maximum(y, 1e-6) ** (1 / 2.4) - 0.055)
        s = np.clip(s, 0, 1)
        # grade: a touch more colour, cool shadows, warm highlights, gentle contrast, darker corners
        Yg = (s * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        s = Yg + (s - Yg) * L['saturation']
        s = s + (1 - Yg) ** 3 * np.array([-0.006, 0.000, 0.020]) + Yg**2 * np.array([0.010, 0.003, -0.012])
        con = L['contrast']
        s = np.clip(s, 0, 1)
        s = s * (1 - con) + con * (s * s * (3 - 2 * s))
        vg = 1 - L['vignette'] * ss(0.60, 1.3, np.hypot(self.xx[None, :] * 0.95, self.yy[:, None] * 1.1))
        s = s * vg[..., None]
        b = (np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)
        return cv2.addWeighted(b, 1.25, cv2.GaussianBlur(b, (0, 0), 1.0), -0.25, 0)


def take_out(rgb, al, boxes, u=1.0, pad=8):
    """remove small things that float in front of plain sky (boxes in full-size pixels)"""
    for x0, y0, x1, y1 in boxes:
        a, b, c, d = (int(round(q * u)) for q in (x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        al[b:d, a:c] = 0
        rgb[b:d, a:c] = 0


if __name__ == '__main__':
    from project import final_render, open_project, work

    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('--scale', type=float)
    a.add_argument('--src')
    a.add_argument('--out')
    a = a.parse_args()
    plan = open_project(a.project, a.scale)
    rgb, al, mist = read(a.src or final_render(plan))
    pic = Look(plan, al.shape[1], al.shape[0]).finish(rgb, al, mist)
    out = a.out or os.path.join(plan.OUT if plan.SCALE == 1 else plan.WORK, plan.NAME + '.png')
    cv2.imwrite(out, pic[..., ::-1])
    cv2.imwrite(work(plan, 'final.png'), pic[..., ::-1])
    print('picture', out, pic.shape[1], 'x', pic.shape[0], flush=True)

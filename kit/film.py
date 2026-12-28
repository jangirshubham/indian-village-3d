"""The build video: every frame is composed from the stage pictures and cut-outs made by prep.py.

  python kit/film.py <project> stills 0.5 12 30      look at single moments first
  python kit/film.py <project> encode [--jobs 2]     draw all frames, join them, add out/sound.wav

Nothing is rendered in 3D here, so a frame takes a fraction of a second.
"""

import argparse
import json
import math
import os
import pickle
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cutouts import enc, grain, paper
from grade import bird_layer, smoke_alpha, ss
from prep import soft_noise
from project import KIT, build_steps, final_render, open_project, timeline, work

cv2.setNumThreads(1)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def spring(p):
    """0 -> 1 with a small overshoot, settled at p = 1"""
    return 1 - math.exp(-6.2 * p) * (math.cos(7.4 * p) + 0.84 * math.sin(7.4 * p))


def mix(a, b, w):
    w = w.astype(np.float32)
    return cv2.blendLinear(np.ascontiguousarray(a), np.ascontiguousarray(b), 1 - w, w)


class Picture:
    """a picture with two smaller copies, so that camera moves neither shimmer nor blur"""

    def __init__(self, a, ow, oh):
        self.H, self.W = a.shape[:2]
        self.ow, self.oh = ow, oh
        base = ow / self.W
        self.sizes = sorted({round(base, 6), round(min(1.0, base * 1.25), 6), 1.0}) if base < 1 else [1.0]
        f = lambda q: cv2.resize(a, (int(round(self.W * q)), int(round(self.H * q))), interpolation=cv2.INTER_AREA)
        self.levels = [f(q) if q < 1 else a for q in self.sizes]

    def _level(self, i, v, flags):
        k, x0, y0 = v
        a = k / self.sizes[i]
        if abs(a - 1) < 1e-6 and abs(k * x0) < 1e-6 and abs(k * y0) < 1e-6:
            return self.levels[i][: self.oh, : self.ow]
        M = np.array([[a, 0, 0.5 * a - k * x0 - 0.5], [0, a, 0.5 * a - k * y0 - 0.5]])
        return cv2.warpAffine(self.levels[i], M, (self.ow, self.oh), flags=flags, borderMode=cv2.BORDER_REPLICATE)

    def at(self, v, flags=cv2.INTER_CUBIC):
        """the picture through view v = (zoom, left, top)"""
        k, S = v[0], self.sizes
        if k >= S[-1] - 1e-4 or len(S) == 1:
            return self._level(len(S) - 1, v, flags)
        i = max([j for j in range(len(S) - 1) if S[j] <= k + 1e-9], default=0)
        f = (k - S[i]) / (S[i + 1] - S[i])
        if f < 0.02:
            return self._level(i, v, flags)
        return cv2.addWeighted(self._level(i, v, flags), 1 - f, self._level(i + 1, v, flags), f, 0)


class Film:
    def __init__(self, plan, wide=False):
        self.plan, self.W, self.H, self.px, self.u = plan, plan.W, plan.H, plan.PX, plan.U
        V = plan.VIDEO
        self.ow = V['width']
        self.oh = int(round(self.ow * plan.H / plan.W / 2)) * 2
        self.ph, self.fps, self.side = V['panel'], V['fps'], 0
        if wide:  # 1920 x 1080: the picture fills the height, the captions stand beside it
            self.oh, self.ow, self.ph = 1080, int(round(1080 * plan.W / plan.H / 2)) * 2, 0
            self.side = 1920 - self.ow
            if self.side < 400:
                sys.exit(
                    '--wide needs a picture of about 4:3 or narrower; for wider ones choose SIZE and VIDEO so that they add up to 16:9'
                )
        self.size = (self.ow + self.side, self.oh + self.ph)
        self.start, self.total, self.grid = timeline(plan)
        self.frames = int(round(self.total * self.fps))
        self.kinds = [s['kind'] for s in plan.STEPS]
        self.nstage = {i: n for n, i, _ in build_steps(plan)}
        self.last = max(self.nstage.values())
        self.moves = [
            (self.start[i] + dt if i >= 0 else self.total + dt, cx * self.u, cy * self.u, w * self.u) for i, dt, cx, cy, w in plan.MOVES
        ]
        self.mem, self.now = {}, None
        self.panel = SidePanel(self) if self.side else Panel(self)

    # ------------------------------------------------------------ pictures and maps, loaded when needed
    def file(self, name):
        return work(self.plan, 'cache', name)

    def pic(self, name):
        if name not in self.mem:
            if name == 'final':
                a = cv2.imread(work(self.plan, 'final.png'))[..., ::-1].copy()
            elif name == 'paper':
                a = np.clip((enc(paper(self.H, self.W)) + grain(self.H, self.W)) * 255 + 0.5, 0, 255).astype(np.uint8)
            else:
                a = np.load(self.file(name + '.npy'))
            self.mem[name] = Picture(a, self.ow, self.oh)
        return self.mem[name]

    def map(self, name, make=None):
        if name not in self.mem:
            self.mem[name] = (make() if make else np.load(self.file(name + '.npy'))).astype(np.float32)
        return self.mem[name]

    def seen(self, a, v):
        """a map through the camera"""
        k, x0, y0 = v
        M = np.array([[k, 0, 0.5 * k - k * x0 - 0.5], [0, k, 0.5 * k - k * y0 - 0.5]])
        return cv2.warpAffine(a, M, (self.ow, self.oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def view(self, t):
        m = self.moves or [(0, self.W / 2, self.H / 2, self.W)]
        a, b = m[0], m[0]
        for a, b in zip(m[:-1], m[1:]):
            if t <= b[0]:
                break
        e = ease((t - a[0]) / max(b[0] - a[0], 1e-6))
        cx, cy = (a[i] + (b[i] - a[i]) * e for i in (1, 2))
        w = min(math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * e), self.W)
        h = w * self.H / self.W
        cx, cy = min(max(cx, w / 2), self.W - w / 2), min(max(cy, h / 2), self.H - h / 2)
        return self.ow / w, cx - w / 2, cy - h / 2

    # ------------------------------------------------------------ cut-outs
    def paste(self, dst, rgb, a, M, hide=None, v=None, at=None):
        """lay a cut-out over dst; M maps cut-out pixels to frame pixels, hide = older things in front of it"""
        h, w = a.shape
        P = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ M[:, :2].T + M[:, 2]
        x0, y0 = np.floor(P.min(0)).astype(int) - 1
        x1, y1 = np.ceil(P.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.ow), min(y1, self.oh)
        if x1 <= x0 or y1 <= y0:
            return
        N = M.copy()
        N[:, 2] -= (x0, y0)
        size = (int(x1 - x0), int(y1 - y0))
        c = cv2.warpAffine(rgb, N, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.warpAffine(a, N, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        al = al.astype(np.float32) / 255
        if hide is not None:
            k, vx, vy = v
            Q = np.array([[k, 0, 0.5 * k + k * (at[0] - vx) - 0.5 - x0], [0, k, 0.5 * k + k * (at[1] - vy) - 0.5 - y0]])
            al = al * (1 - cv2.warpAffine(hide, Q, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255)
        dst[y0:y1, x0:x1] = cv2.blendLinear(np.ascontiguousarray(dst[y0:y1, x0:x1]), c, 1 - al, al)

    def spring_up(self, dst, q, p, v):
        """draw a cut-out p of the way through its jump (0 = not there, 1 = landed)"""
        if p <= 0:
            return
        s = spring(p) if p < 1.25 else 1.0
        if s > 1 and q['area'] > 90000:
            s = 1 + (s - 1) * 0.45  # big things bounce less
        if q['grow'] == 'y':
            sx, sy = 1.0, s if s <= 1 else 1 + (s - 1) * 0.3
        else:
            sx, sy = (0.70 + 0.30 * s) * min(1, 0.35 + s * 1.2) if s <= 1 else 1 - (s - 1) * 0.5, s
        if sy < 0.012:
            return
        k, vx, vy = v
        rgb, a, rx, ry = q['rgb'], q['a'], 1.0, 1.0
        if k * max(sx, sy) < 0.8:  # small on screen: use a smaller, smoother copy
            if 'rgb6' not in q:
                q['rgb6'] = cv2.resize(rgb, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
                q['a6'] = cv2.resize(a, (q['rgb6'].shape[1], q['rgb6'].shape[0]), interpolation=cv2.INTER_AREA)
            rx, ry = q['rgb6'].shape[1] / rgb.shape[1], q['rgb6'].shape[0] / rgb.shape[0]
            rgb, a = q['rgb6'], q['a6']
        Ax, Ay = k * sx / rx, k * sy / ry
        tx = 0.5 * Ax + k * (q['ax'] + sx * (q['x0'] - q['ax']) - vx) - 0.5
        ty = 0.5 * Ay + k * (q['ay'] + sy * (q['y0'] - q['ay']) - vy) - 0.5
        self.paste(dst, rgb, a, np.array([[Ax, 0, tx], [0, Ay, ty]]), q['oc'], v, (q['ox'], q['oy']))

    # ------------------------------------------------------------ the steps
    def opening(self, i, t, v, s):
        q = ['final', 'colour'] + [f'N{n}' for n in range(self.last, 0, -1)] + ['paper']
        hold = s.get('hold', s['secs'] / 2)
        x = (t - hold) / ((s['secs'] - hold) / (len(q) - 1))
        if x <= 0:
            return self.pic('final').at(v).copy()
        j = min(int(x), len(q) - 2)
        f = float(ss(0, 1, x - j))
        return cv2.addWeighted(self.pic(q[j]).at(v), 1 - f, self.pic(q[j + 1]).at(v), f, 0)

    def land(self, i, t, v, s):
        def near_to_far(a, b, other, wobble=0.0):
            D, g = np.load(self.file('dist.npy')), np.load(self.file('ground.npy')) > 127
            nm = np.clip(np.log(np.maximum(D, 11) / 11.0) / math.log(330 / 11.0), 0, 1)
            return np.where(g, a + b * nm + wobble * (soft_noise(self.H, self.W, 9, 7, 3) - 0.5), other)

        T0 = self.map('T ground', lambda: near_to_far(0.10, 1.05, 0.95, 0.30))
        T1 = self.map('T track', lambda: near_to_far(1.05, 1.45, 3.1))
        im = mix(self.pic('paper').at(v), self.pic('N0').at(v), ss(0, 0.30, t - self.seen(T0, v)))
        im = mix(im, self.pic('N1').at(v), ss(0, 0.28, t - self.seen(T1, v)))
        if 1.55 < t < 3.3:
            if 'hills' not in self.mem:
                a = np.load(self.file('horizon.npy'))
                ys = np.where(a.max(1) > 40)[0]
                if len(ys):
                    y0, y1 = max(ys.min() - 2, 0), ys.max() + 3
                    self.mem['hills'] = dict(
                        x0=0,
                        y0=y0,
                        rgb=np.load(self.file('N1.npy'))[y0:y1],
                        a=a[y0:y1],
                        ax=self.W / 2,
                        ay=float(y1),
                        grow='y',
                        oc=None,
                        ox=0,
                        oy=0,
                        area=1e6,
                    )
                else:
                    self.mem['hills'] = None
            if self.mem['hills']:
                self.spring_up(im, self.mem['hills'], (t - 1.6) / 1.35, v)
        return im

    def pop(self, i, t, v, s):
        n = self.nstage[i]
        if 'cuts' not in self.mem:
            self.mem['cuts'] = pickle.load(open(self.file(f'cuts{n}.pkl'), 'rb'))
        cuts = self.mem['cuts']
        ends = [q['t'] + q['dur'] for q in cuts] or [0]
        if t > max(ends) + 0.4:
            return self.pic(f'N{n}').at(v).copy()
        if t < 0.12:
            return self.pic(f'N{n-1}').at(v).copy()
        im = mix(self.pic(f'N{n-1}').at(v), self.pic(f'P{n}').at(v), ss(0, 0.30, t - self.seen(self.map(f'Ts{n}'), v)))
        if t > min(ends) - 0.05:
            im = mix(im, self.pic(f'N{n}').at(v), ss(0, 0.12, t - self.seen(self.map(f'Tl{n}'), v)))
        for q in cuts:  # far to near; landed ones stay on top until the whole step has settled
            self.spring_up(im, q, min((t - q['t']) / q['dur'], 1.6), v)
        return im

    def spread(self, i, t, v, s):
        n = self.nstage[i]
        if t > s['secs'] - 0.02:
            return self.pic(f'N{n}').at(v).copy()
        if t < 0.1:
            return self.pic(f'N{n-1}').at(v).copy()
        k, T = v[0], self.seen(self.map(f'T{n}'), v) * (s['secs'] / 3.6)
        A = np.maximum(self.seen(self.map(f'A{n}'), v) * k, 1.0)
        p = ss(0, 0.55, t - T)
        g = self.pic(f'G{n}').at(v, cv2.INTER_LINEAR).astype(np.float32) / 255
        now = self.pic(f'N{n}').at(v)
        im = mix(self.pic(f'N{n-1}').at(v), now, np.where(g > 0.03, ss(0.50, 0.60, t - T), ss(0.05, 0.5, t - T)))
        if 'gx' not in self.mem:
            self.mem['gx'], self.mem['gy'] = np.meshgrid(np.arange(self.ow, dtype=np.float32), np.arange(self.oh, dtype=np.float32))
        gx, gy = self.mem['gx'], self.mem['gy']
        y = (gy + A * (1 - p) * (1 - np.exp(-(self.oh - 1 - gy) / (2.6 * A)))).astype(np.float32)  # blades rise into place
        up = cv2.remap(now, gx, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ga = cv2.remap(g, gx, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * np.clip(p * 5, 0, 1)
        return mix(im, up, ga)

    def _paint_times(self, s):
        """when each pixel gets its colour: thing by thing, in a wave that starts at s['origin']"""
        W, H, u = self.W, self.H, self.u
        idx = np.load(self.file('idx.npy'))
        names = [''] + json.load(open(self.file('names.json')))
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        hx, hy = (q * u for q in s['origin'])
        hold, speed, begin = s.get('hold', 480) * u, s.get('speed', 880) * u, s.get('begin', 2.75)
        wave = lambda x, y: np.maximum(np.hypot(x - hx, (y - hy) * 1.15) - hold, 0) / speed
        n = soft_noise(H, W, 12, 9, 8) - 0.5
        T = begin + wave(X, Y) + 0.30 * n
        flat = idx.ravel()
        cnt = np.bincount(flat, minlength=len(names))
        sx, sy = np.bincount(flat, X.ravel(), len(names)), np.bincount(flat, Y.ravel(), len(names))
        yy, pos = Y.ravel()[np.argsort(flat, kind='stable')], np.concatenate([[0], np.cumsum(cnt)])
        lo, hi = np.zeros(len(names), np.float32), np.ones(len(names), np.float32)
        To, use, g = np.zeros(len(names), np.float32), np.zeros(len(names), bool), np.random.default_rng(4)
        for i, nm in enumerate(names):
            if i == 0 or cnt[i] == 0 or re.match(s['loose'], nm):
                continue  # ground, grass and the like follow the wave pixel by pixel
            q = yy[pos[i] : pos[i + 1]]
            lo[i], hi[i], use[i] = np.percentile(q, 1), np.percentile(q, 99) + 1, True
            first = next((t for pat, t in s.get('first', {}).items() if re.match(pat, nm)), None)
            To[i] = first if first is not None else begin - 0.05 + float(wave(sx[i] / cnt[i], sy[i] / cnt[i])) + g.uniform(-0.06, 0.10)
        fill = np.clip((Y - lo[idx]) / (hi[idx] - lo[idx]), 0, 1)  # paint runs down each thing
        big = np.minimum(cnt[idx] / (120000.0 * u * u), 1)
        T = np.where(use[idx], To[idx] + fill * (0.22 + 0.38 * big) + 0.05 * n, T)
        T[idx == 0] = np.minimum(T[idx == 0], s['secs'] - 2.6)
        return T

    def colour(self, i, t, v, s):
        clay = self.pic(f'N{self.last}')
        if t < 0.3:
            return clay.at(v).copy()
        if t > s['secs'] - 0.6:
            return self.pic('colour').at(v).copy()
        T = self.map('T paint', lambda: self._paint_times(s))
        c = self.pic('colour').at(v)
        if s.get('before') and t < s.get('drawn_by', 4.0):  # drawings on walls and floors appear stroke by stroke
            D = self.map('T drawing', lambda: self.plan.drawing_times(self.plan))
            c = mix(self.pic('bare').at(v), c, ss(0, 0.07, t - self.seen(D, v)))
        return mix(clay.at(v), c, ss(0, 0.20, t - self.seen(T, v)))

    def light(self, i, t, v, s):
        def sweep():
            X, Y = np.meshgrid(np.arange(self.W) / self.W, np.arange(self.H) / self.H)
            if self.plan.SUN['az'] > 0:
                X = 1 - X  # the sun is on the right
            return (0.25 + 1.35 * X + 0.25 * (1 - Y)) * (s['secs'] / 3.6)

        T = self.seen(self.map('T light', sweep), v)
        lit = self.pic('sun' if 'sky' in self.kinds else 'mist')  # without a sky step the sky arrives with the light
        im = mix(self.pic('colour').at(v), lit.at(v), ss(0, 1.15, t - T))
        flash = np.exp(-(((t - T - 0.55) / 0.38) ** 2)) * 0.16 if s.get('flash', True) else np.zeros(1)
        if flash.max() > 0.004:
            im = np.clip(im + flash[..., None] * np.array([255, 196, 110], np.float32), 0, 255).astype(np.uint8)
        return im

    def sky(self, i, t, v, s, left):
        W, H = self.W, self.H
        if 'T sky' not in self.mem:
            from grade import read

            _, al, mist = read(final_render(self.plan))
            self.mem['alpha'] = al
            Y = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32) / H
            self.mem['T sky'] = (0.20 + 1.45 * np.clip((0.367 - Y) / 0.367, 0, 1) + 0.75 * (soft_noise(H, W, 7, 5, 21) - 0.5)).astype(
                np.float32
            )
            nm = np.clip(np.log((mist * 1400 + 12) / 14.0) / math.log(1000 / 14.0), 0, 1)
            self.mem['T mist'] = np.where(al > 0.5, 1.55 + 1.75 * (1 - nm), 1.55).astype(np.float32)
            clear = 1 - al
            clear[al < 0.02] = 1
            self.mem['clear'] = clear.astype(np.float32)
        if t < 2.9:
            im = mix(self.pic('sun').at(v), self.pic('sky').at(v), ss(0, 0.55, t - self.seen(self.mem['T sky'], v)))
        else:
            im = self.pic('sky').at(v)
        if t < 4.9:
            im = mix(im, self.pic('mist').at(v), ss(0, 1.1, t - self.seen(self.mem['T mist'], v)))
        else:
            im = self.pic('mist').at(v)
        im = im.copy()
        self.alive(im, v, t, left, ss(2.6, 4.6, t), ss(2.3, 3.2, t))
        return im

    def alive(self, im, v, t, left, smoke, birds):
        """the moving parts of the finished picture; at left = 0 they stand exactly where the picture has them"""
        k, vx, vy = v
        L, W, H = self.plan.LOOK, self.W, self.H
        if 'floaters' not in self.mem:
            F, al, u = self.pic('final').levels[-1], self.mem['alpha'], self.u
            self.mem['floaters'] = []
            for q in self.plan.FLOATERS:
                x0, y0, x1, y1 = (int(round(c * u)) for c in q['box'])
                x0, y0, x1, y1 = max(x0 - 3, 0), max(y0 - 3, 0), x1 + 3, y1 + 3
                self.mem['floaters'].append((F[y0:y1, x0:x1].copy(), (np.clip(al[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)))
        for q, (rgb, a) in zip(self.plan.FLOATERS, self.mem['floaters']):
            p, wob, u = (t - q.get('at', 2.0)) / 2.3, q.get('wobble', 1.0), self.u
            if p <= 0:
                continue
            e, near = 1 - (1 - min(p, 1)) ** 3, min(1, left / 1.2)
            x0, y0, x1, y1 = q['box']
            cx, cy, (fx, fy) = (x0 + x1) / 2, (y0 + y1) / 2, q['rise_from']
            sway = math.sin(left * 1.9 * wob) * near
            x = (fx + (cx - fx) * e + 26 * math.sin(p * 5) * (1 - e) + sway * 7) * u
            y = (fy + (cy - fy) * e + math.sin(left * 2.7 * wob) * 4 * near) * u
            size, tilt = (0.45 + 0.55 * e) * k, 0.55 * math.sin(p * 6) * (1 - e) + sway * 0.13
            h, w = a.shape
            c, d = math.cos(tilt) * size, math.sin(tilt) * size
            M = np.array([[c, -d, 0], [d, c, 0]])
            M[:, 2] = np.array([k * (x - vx) - 0.5, k * (y - vy) - 0.5]) - M[:, :2] @ np.array([w / 2 - 0.5, h / 2 - 0.5])
            self.paste(im, rgb, (a * min(1, p * 5)).astype(np.uint8) if p < 0.2 else a, M)
        for s in L.get('smoke', []) if smoke > 0 else []:
            hh = s.get('height', 0.30)
            xs, ys = ((s['x'] - 0.052) * W, (s['x'] + 0.128) * W), ((s['y'] - hh - 0.007) * H, (s['y'] + 0.002) * H)
            a0, a1 = (int(np.clip(k * (q - vx), 0, self.ow)) for q in xs)
            b0, b1 = (int(np.clip(k * (q - vy), 0, self.oh)) for q in ys)
            if a1 - a0 < 4 or b1 - b0 < 4:
                continue
            X, Y = np.meshgrid(((np.arange(a0, a1) + 0.5) / k + vx) / W, ((np.arange(b0, b1) + 0.5) / k + vy) / H)
            X, Y = X.astype(np.float32), Y.astype(np.float32)
            a = smoke_alpha(X, Y, s, left * 0.5) * np.clip((smoke * 1.5 - np.clip((s['y'] - Y) / hh, 0, 1)) / 0.5, 0, 1)
            R = im[b0:b1, a0:a1].astype(np.float32)
            im[b0:b1, a0:a1] = (R * (1 - a[..., None]) + np.array([221, 218, 226], np.float32) * a[..., None] + 0.5).astype(np.uint8)
        if birds > 0 and L.get('birds'):
            lay = bird_layer((self.oh, self.ow), L['birds'], lambda x, y: (k * (x * W - vx), k * (y * H - vy)), W * k / 1000, left)
            ys = np.where(lay.max(1))[0]
            if len(ys):
                a, b = ys.min(), ys.max() + 1
                m = (lay.astype(np.float32) / 255 * 0.78 * birds * self.seen(self.mem['clear'], v))[a:b, :, None]
                im[a:b] = (im[a:b] * (1 - m) + np.array([74, 70, 84], np.float32) * m + 0.5).astype(np.uint8)

    def end(self, i, t, v, s, left):
        if left < 1e-6:
            return self.pic('final').at(v)
        if 'clear' not in self.mem:
            self.sky(i, 5.5, v, s, left)
        im = self.pic('mist').at(v).copy()
        self.alive(im, v, 99.0, left, 1.0, 1.0)
        return cv2.addWeighted(im, left / 0.5, self.pic('final').at(v), 1 - left / 0.5, 0) if left < 0.5 else im

    # ------------------------------------------------------------ one frame
    def step_at(self, t):
        return max(j for j, q in enumerate(self.start) if q <= t + 1e-9)

    def frame(self, t):
        i = self.step_at(t)
        s, tl, v, left = self.plan.STEPS[i], t - self.start[i], self.view(t), max(self.total - 1 / self.fps - t, 0.0)
        if self.now != i:  # new step: free everything except what lives on
            keep = {'paper'} | (
                {'clear', 'alpha', 'T sky', 'T mist', 'floaters', 'mist', 'final'} if s['kind'] in ('sky', 'end') else set()
            )
            self.mem = {k: q for k, q in self.mem.items() if k in keep}
            self.now = i
        f = getattr(self, s['kind'])
        im = f(i, tl, v, s, left) if s['kind'] in ('sky', 'end') else f(i, tl, v, s)
        if self.side:
            return np.concatenate([self.panel.draw(t, i, tl), im], 1)
        return np.concatenate([im, self.panel.draw(t, i, tl)], 0) if self.ph else im


class Panel:
    """caption strip under the picture: step number, title, one line of text and a progress border"""

    LOOK = dict(
        back=(124, 46, 27),
        text=(250, 241, 226),
        accent=(247, 173, 38),
        soft=(240, 217, 190),
        border='triangles',
        pieces=36,
        plaster=True,
        title_font='fonts/YatraOne.ttf',
        text_font='fonts/Mukta-Medium.ttf',
    )

    def __init__(self, film):
        self.f, self.L = film, {**self.LOOK, **film.plan.PANEL}
        self.W, self.H = film.ow, film.ph
        self.s = self.W / 1440  # sizes below are for a 1440 x 360 strip
        if not self.H:
            return
        font = lambda n, z: ImageFont.truetype(n if os.path.exists(n) else os.path.join(KIT, n), int(round(z * self.s)))
        self.big, self.small = font(self.L['title_font'], 122), font(self.L['text_font'], 57)
        self.words, self.drawn = {}, (None, None)
        self.back = self._back().astype(np.float32)
        kinds = film.kinds
        self.numbered = [i for i, k in enumerate(kinds) if k not in ('opening', 'end')]

    def _back(self):
        W, H = self.W, self.H
        k = np.ones((H, W), np.float32)
        if self.L['plaster']:  # hand-smoothed plaster
            g = cv2.resize(soft_noise(1800, 2400, 10, 8, 77), (W, H), interpolation=cv2.INTER_AREA) - 0.5
            n = lambda s: np.random.default_rng(s).normal(0, 1, (H, W)).astype(np.float32)
            k = 1 + g * 0.22 + cv2.GaussianBlur(n(1), (0, 0), 0.9) * 0.035 + cv2.GaussianBlur(n(2), (0, 0), 9, sigmaY=2.2) * 6 * 0.035
        e = min(10, H)
        k[:e] *= np.linspace(0.72, 1, 10)[:e, None]
        return np.clip(np.array(self.L['back'], np.float32) * k[..., None], 0, 255).astype(np.uint8)

    def _border(self, done):
        """progress: triangles as on the painted hut, or a simple line"""
        S, s, W, n = 3, self.s, self.W, self.L['pieces']
        h = int(round(100 * s))
        im = Image.new('L', (W * S, h * S), 0)
        d = ImageDraw.Draw(im)
        q = S * s
        if self.L['border'] == 'line':
            d.rectangle([60 * q, 44 * q, (1440 - 60) * q, 52 * q], fill=70)
            d.rectangle([60 * q, 44 * q, (60 + 1320 * done) * q, 52 * q], fill=255)
            return np.asarray(im.resize((W, h), Image.LANCZOS), np.float32) / 255
        tw, g = 1440 / n, np.random.default_rng(9)
        for y in (16, 78):
            d.line([(0, y * q), (1440 * q, y * q)], fill=255, width=int(round(5 * q)))
        for i in range(n):
            j = g.normal(0, 0.9, 6)
            a, b = ((i + 0.07) * tw + j[0], 73 + j[1] * 0.4), ((i + 0.93) * tw + j[2], 73 + j[3] * 0.4)
            c = ((i + 0.5) * tw + j[4], 24 + j[5])
            f = min(max(done * n - i, 0), 1)
            P = [tuple(v * q for v in p) for p in (a, b, c)]
            d.line(P + [P[0]], fill=76, width=max(1, int(round(2 * q))))
            if f > 0:
                d.polygon([(x, 73 * q - (73 * q - y) * f) if y < 60 * q else (x, y) for x, y in P], fill=int(255 * min(1, f * 1.5)))
            if f >= 1:
                x = (i + 0.5) * tw
                d.ellipse([(x - 4.6) * q, (92 - 4.6) * q, (x + 4.6) * q, (92 + 4.6) * q], fill=255)
        return np.asarray(im.resize((W, h), Image.LANCZOS), np.float32) / 255

    def _words(self, i):
        if i not in self.words:
            st, s, out, x = self.f.plan.STEPS[i], self.s, [], 60

            def write(txt, xy, font, colour):
                im = Image.new('L', (self.W, self.H), 0)
                ImageDraw.Draw(im).text((xy[0] * s, xy[1] * s), txt, font=font, fill=255, anchor='ls')
                a = np.asarray(im, np.float32) / 255
                ys = np.where(a.max(1) > 0)[0]
                if len(ys):
                    out.append((a, colour, ys.min(), ys.max() + 1))
                right = xy[0] * s + font.getlength(txt)
                if right > self.W - 20 * s:
                    print(f'  caption too long: "{txt}" runs {right - self.W + 20 * s:.0f} px past the edge')

            if i in self.numbered:
                num = str(self.numbered.index(i) + 1)
                write(num, (x, 230), self.big, self.L['accent'])
                x += int(self.big.getlength(num) / s) + 40
            write(st['title'], (x, 230), self.big, self.L['text'])
            write(st['text'], (62, 318), self.small, self.L['soft'])
            self.words[i] = out
        return self.words[i]

    def draw(self, t, i, tl):
        f, s = self.f, self.f.plan.STEPS[i]
        a, b = f.start[self.numbered[0]], f.start[self.numbered[-1]] + f.plan.STEPS[self.numbered[-1]]['secs']
        hold = s.get('hold', s['secs'] / 2)
        done = 1 - float(ss(hold, s['secs'], tl)) if s['kind'] == 'opening' else min(max((t - a) / (b - a), 0.0), 1.0)
        key = int(done * self.L['pieces'] * 12)
        if self.drawn[0] != key:
            self.drawn = (key, self._border(done)[..., None])
        im, bd = self.back.copy(), self.drawn[1]
        edge = np.s_[:, -bd.shape[1] :] if f.side else np.s_[: len(bd)]
        im[edge] = im[edge] * (1 - bd) + np.array(self.L['text'], np.float32) * bd

        def lay(j, w):
            for m, c, y0, y1 in self._words(j):
                k = (m * w)[y0:y1, :, None]
                im[y0:y1] = im[y0:y1] * (1 - k) + np.array(c, np.float32) * k

        if i > 0 and tl < 0.16:
            lay(i - 1, 1 - tl / 0.16)
        if i == 0:
            lay(0, np.float32(1))
        elif tl > 0.10:  # the title is wiped on from the left, like a brush stroke
            soft = 160 * self.s
            lay(i, np.clip((ease((tl - 0.10) / 0.75) * (self.W + soft) - np.arange(self.W, dtype=np.float32)[None, :]) / soft, 0, 1))
        return (np.clip(im, 0, 255) + 0.5).astype(np.uint8)


class SidePanel(Panel):
    """the same captions as a column to the left of the picture, for widescreen films"""

    def __init__(self, film):
        self.f, self.L = film, {**self.LOOK, **film.plan.PANEL}
        self.w, self.h = film.side, film.oh
        self.W, self.H, self.s = self.h, self.w, self.h / 1440  # drawn lying down, like the strip, then turned
        self.back = np.rot90(self._back(), -1).astype(np.float32)
        self.W, self.s = self.w, 0.75
        self.words, self.drawn = {}, (None, None)
        self.numbered = [i for i, k in enumerate(film.kinds) if k not in ('opening', 'end')]
        self.room = self.w - 48 - 75 - 22
        words = [w for q in film.plan.STEPS for w in q['title'].split()]
        z = 92
        while max(self._font('title_font', z).getlength(w) for w in words) > self.room:
            z -= 1
        self.z = z

    def _font(self, which, z):
        n = self.L[which]
        return ImageFont.truetype(n if os.path.exists(n) else os.path.join(KIT, n), z)

    def _border(self, done):
        self.W = self.h
        b = np.rot90(super()._border(done), -1)
        self.W = self.w
        return b

    def _words(self, i):
        if i not in self.words:
            st, out = self.f.plan.STEPS[i], []

            def write(txt, y, font, colour):
                im = Image.new('L', (self.w, self.h), 0)
                ImageDraw.Draw(im).text((48, y), txt, font=font, fill=255, anchor='ls')
                a = np.asarray(im, np.float32) / 255
                ys = np.where(a.max(1) > 0)[0]
                out.append((a, colour, ys.min(), ys.max() + 1))

            def lines(txt, font):
                rows = ['']
                for w in txt.split():
                    new = (rows[-1] + ' ' + w).strip()
                    rows = rows[:-1] + [new] if font.getlength(new) <= self.room else rows + [w]
                return rows

            y = 400
            if i in self.numbered:
                write(str(self.numbered.index(i) + 1), y, self._font('title_font', 190), self.L['accent'])
            y += 60 + self.z * 0.6
            big, small = self._font('title_font', self.z), self._font('text_font', 38)
            for q in lines(st['title'], big):
                write(q, y, big, self.L['text'])
                y += self.z * 1.08
            for q in lines(st['text'], small):
                write(q, y, small, self.L['soft'])
                y += 50
            self.words[i] = out
        return self.words[i]


# ---------------------------------------------------------------- output
def encode(film, a, b, path, crf, preset):
    """frames [a, b) -> path; written under a temporary name so that a stopped run never looks finished"""
    part = path.replace('.mp4', '_part.mp4')
    size = '%dx%d' % film.size
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size, '-r', str(film.fps), '-i', '-']
    cmd += [
        '-vf',
        'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
        '-c:v',
        'libx264',
        '-crf',
        str(crf),
        '-preset',
        preset,
        '-g',
        '60',
    ]
    cmd += [
        '-colorspace',
        'bt709',
        '-color_primaries',
        'bt709',
        '-color_trc',
        'bt709',
        '-color_range',
        'tv',
        '-video_track_timescale',
        '15360',
        part,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(a, b):
        p.stdin.write(film.frame(i / film.fps).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit('ffmpeg failed')
    os.replace(part, path)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('what', choices=['stills', 'encode', 'part'])
    a.add_argument('more', nargs='*')
    a.add_argument('--scale', type=float)
    a.add_argument('--jobs', type=int, default=os.cpu_count() or 2)
    a.add_argument('--crf', type=float, default=22)
    a.add_argument('--preset', default='medium')
    a.add_argument('--wide', action='store_true', help='1920 x 1080 with the captions at the side, for YouTube')
    a = a.parse_args()
    plan = open_project(a.project, a.scale)
    film = Film(plan, a.wide)
    if a.what == 'stills':
        for q in a.more:
            p = work(plan, 'stills', f'{float(q):06.2f}.png')
            cv2.imwrite(p, film.frame(min(float(q), film.total - 1 / film.fps))[..., ::-1])
            print(p, flush=True)
    elif a.what == 'part':
        encode(film, int(a.more[0]), int(a.more[1]), a.more[2], a.crf, a.preset)
    else:  # split the film at step boundaries, one process per part, then join without re-encoding
        cuts, goal = [0], film.frames / max(a.jobs, 1)
        for q in [int(round(s * film.fps)) for s in film.start[1:]]:
            if q - cuts[-1] >= goal * 0.8 and film.frames - q > goal * 0.4:
                cuts.append(q)
        cuts.append(film.frames)
        parts, runs = [], []
        for n, (x, y) in enumerate(zip(cuts[:-1], cuts[1:])):
            parts.append(work(plan, 'parts', f'{n}.mp4'))
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                a.project,
                'part',
                str(x),
                str(y),
                parts[-1],
                '--crf',
                str(a.crf),
                '--preset',
                a.preset,
            ]
            runs.append(subprocess.Popen(cmd + (['--scale', str(a.scale)] if a.scale else []) + (['--wide'] if a.wide else [])))
        if any([r.wait() for r in runs]):
            sys.exit('a part failed')
        lst = work(plan, 'parts', 'list.txt')
        open(lst, 'w').write(''.join(f"file '{p}'\n" for p in parts))
        out = os.path.join(
            plan.OUT if plan.SCALE == 1 else plan.WORK,
            plan.NAME + (' - How It Was Made (widescreen).mp4' if a.wide else ' - How It Was Made.mp4'),
        )
        snd = work(plan, 'sound.wav')
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst]
        cmd += ['-i', snd, '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '176k'] if os.path.exists(snd) else []
        subprocess.run(cmd + ['-c:v', 'copy', '-movflags', '+faststart', out], check=True)
        print('film', out, '%.1f s' % film.total, '%.1f MB' % (os.path.getsize(out) / 1e6), flush=True)

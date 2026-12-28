"""Turns stage renders into what the film needs: graded pictures, object cut-outs and "when does this pixel change" maps.

  python kit/prep.py <project> [--scale S] [--only 1,2,colour,light]

For every step that pops things up, three pictures are kept:
  N(k-1)  the stage before
  P(k)    this stage with its new objects taken out again: old picture, new shadows
  N(k)    this stage, finished
The film fades N(k-1) -> P(k) as shadows arrive and lets the cut-outs land on top of P(k).
"""

import argparse
import json
import math
import pickle

import cv2
import numpy as np

from cutouts import Stage, neutral
from grade import Look, read, take_out
from project import build_steps, final_render, open_project, timeline, work


def u8(m):
    return (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)


def soft_noise(H, W, sx, sy, seed):
    g, t, a, n = np.random.default_rng(seed), np.zeros((H, W), np.float32), 1.0, 0
    for o in range(4):
        q = g.uniform(0, 1, (max(2, int(sy * 2**o)), max(2, int(sx * 2**o)))).astype(np.float32)
        t += a * cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC)
        n += a
        a *= 0.5
    return t / n


def odd(x):
    return max(3, int(round(x)) | 1)


class Prep:
    def __init__(self, plan):
        self.plan, self.W, self.H, self.px = plan, plan.W, plan.H, plan.PX
        self.start, self.total, self.grid = timeline(plan)
        self.steps = build_steps(plan)
        # everything that pops, with its distance, to decide what stands in front of what
        self.depths = [(q['objects'], q['depth'], n) for n, _, s in self.steps for q in s.get('things', [])]

    def path(self, name):
        return work(self.plan, 'cache', name)

    def save(self, name, a):
        np.save(self.path(name + '.npy'), a)

    def load(self, name):
        return np.load(self.path(name + '.npy'))

    def stage(self, name):
        return Stage(work(self.plan, 'stages', f'{name}.exr'))

    # ------------------------------------------------------------ steps
    def land(self):
        a, b = self.stage(0), self.stage(1)
        s = next(s for _, _, s in self.steps if s['kind'] == 'land')
        self.save('N0', neutral(a.rgb, a.al, a.mist))
        self.save('N1', neutral(b.rgb, b.al, b.mist))
        self.save('ground', u8(b.mask(s['ground'])))
        self.save('horizon', u8(b.mask(s['horizon'])) if s.get('horizon') else np.zeros((self.H, self.W), np.uint8))
        self.save('dist', (b.mist * 1400 + 12).astype(np.float32))

    def _pieces(self, m, min_area):
        b = (m > 0.18).astype(np.uint8)
        b = cv2.dilate(b, np.ones((odd(5 * self.px),) * 2, np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        out = [(lab == i).astype(np.float32) * m for i in range(1, n) if st[i, 4] >= min_area * self.px**2]
        return out or [m]

    def pop(self, k, step):
        W, H, px = self.W, self.H, self.px
        now, before = self.stage(k), self.stage(k - 1)
        cur, prev = neutral(now.rgb, now.al, now.mist), self.load(f'N{k-1}')
        self.save(f'N{k}', cur)
        cuts = []
        for q in step['things']:
            m = now.mask(q['objects'])
            if m.max() < 0.1:
                print(f"  {q['name']}: not visible from this camera")
                continue
            front = np.zeros((H, W), np.float32)  # older things that stand nearer hide it
            for pat, d, n in self.depths:
                if n < k and d < q['depth'] - 0.3:
                    front += before.mask(pat)
            front = np.clip(front, 0, 1)
            parts = [(m, q['at'], q['name'])]
            if q.get('split'):
                ps = self._pieces(m, 90)
                cx = [(p * np.arange(W)).sum() / p.sum() for p in ps]
                rank, half = np.argsort(np.argsort(cx)), self.grid / 2
                late = lambda i: q['at'] + q.get('spread', 0.5) * rank[i] / max(len(ps) - 1, 1)
                parts = [(p, round(round(late(i) / half) * half, 4), f"{q['name']}{rank[i]}") for i, p in enumerate(ps)]
            for p, at, name in parts:
                ys, xs = np.where(p > 0.04)
                if len(ys) == 0:
                    continue
                x0, y0 = max(xs.min() - 2, 0), max(ys.min() - 2, 0)
                x1, y1 = min(xs.max() + 3, W), min(ys.max() + 3, H)
                a = p[y0:y1, x0:x1]
                foot = a[-max(4, (y1 - y0) // 7) :].sum(0) + 1e-6
                ax, ay = x0 + (foot * np.arange(x1 - x0)).sum() / foot.sum(), y1 - 2
                if q.get('ax') == 'left':
                    ax = x0 + 6 * px
                if q.get('ax') == 'top':
                    ay = y0 + 3 * px
                if q.get('ax') == 'legs':
                    ax, ay = x0 + (x1 - x0) * 0.22, y0 + (y1 - y0) * 0.62
                X0, Y0 = int(max(x0 - 30 * px, 0)), int(max(y0 - 40 * px, 0))
                X1, Y1 = int(min(x1 + 30 * px, W)), int(min(y1 + 12 * px, H))
                hide = front[Y0:Y1, X0:X1]
                cuts.append(
                    dict(
                        name=name,
                        thing=q['name'],
                        x0=x0,
                        y0=y0,
                        rgb=cur[y0:y1, x0:x1].copy(),
                        a=u8(a),
                        ax=float(ax),
                        ay=float(ay),
                        t=at,
                        dur=q['secs'],
                        depth=q['depth'],
                        grow=q.get('grow', 'xy'),
                        oc=u8(hide) if hide.max() > 0.02 else None,
                        ox=X0,
                        oy=Y0,
                        area=float(a.sum()) / px**2,
                        note=q.get('note'),
                        sound=q.get('sound'),
                    )
                )
        # when does each pixel change? shadows arrive with their owner, the object itself once its cut-out has landed
        s = max(2, int(round(8 * px)))
        h, w = H // s, W // s
        num, den = np.zeros((h, w), np.float32), np.full((h, w), 1e-6, np.float32)
        T, hit = np.zeros((H, W), np.float32), np.zeros((H, W), bool)
        ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(11 * px),) * 2)
        for q in cuts:
            a = np.zeros((H, W), np.uint8)
            a[q['y0'] : q['y0'] + q['a'].shape[0], q['x0'] : q['x0'] + q['a'].shape[1]] = q['a']
            sm = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
            far = np.full((h, w), 99.0, np.float32)
            d = cv2.distanceTransform((sm < 20).astype(np.uint8), cv2.DIST_L2, 5) if (sm >= 20).any() else far
            g = np.exp(-((d / 7.0) ** 1.3)) + 1e-5 * np.exp(-d / 60.0)
            num += g * (q['t'] + q['dur'] * 0.30)
            den += g
            b = cv2.dilate((a > 6).astype(np.uint8), ring) > 0
            T[b] = np.maximum(np.where(hit[b], T[b], 0), q['t'] + q['dur'])
            hit |= b
        Ts = cv2.GaussianBlur((num / den).astype(np.float32), (0, 0), 7)
        self.save(f'Ts{k}', cv2.resize(Ts, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32))
        Tl = np.where(hit, T, 0).astype(np.float32)
        Tl = np.where(hit, T, cv2.dilate(Tl, np.ones((odd(9 * px),) * 2, np.uint8)))  # a margin, so edges do not blend into "never"
        Tl[Tl == 0] = 99
        self.save(f'Tl{k}', Tl.astype(np.float32))
        # plate: the light on hidden ground is estimated from the ground that stays visible around it
        sz = (W // 4, H // 4)
        o = 1 - cv2.dilate(hit.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        top, low = 0, 0
        for sg, wt in ((5, 1.0), (18, 1e-2), (70, 1e-4)):
            f = lambda im: cv2.GaussianBlur(
                cv2.resize(im.astype(np.float32) * o[..., None], sz, interpolation=cv2.INTER_AREA), (0, 0), max(sg * px, 1)
            )
            top, low = top + wt * f(cur), low + wt * f(prev)
        ratio = cv2.resize(np.clip((top + 1e-4) / (low + 1e-4), 0.3, 1.6), (W, H), interpolation=cv2.INTER_LINEAR)
        self.save(f'P{k}', np.where(o[..., None] > 0.5, cur, np.clip(prev * ratio, 0, 255)).astype(np.uint8))
        cuts.sort(key=lambda q: -q['depth'])
        pickle.dump(cuts, open(self.path(f'cuts{k}.pkl'), 'wb'))
        print(f"  {step['title']}: {len(cuts)} cut-outs, last one lands after {T.max():.2f} s of {step['secs']}", flush=True)
        if T.max() + 0.4 > step['secs']:
            print('  note: this step is too short for its last things; raise secs or start them earlier')

    def spread(self, k, step):
        """grass and crops grow from near to far"""
        W, H = self.W, self.H
        s = self.stage(k)
        self.save(f'N{k}', neutral(s.rgb, s.al, s.mist))
        self.save(f'G{k}', u8(s.mask(step['objects'])))
        D = np.maximum(s.mist * 1400 + 12, 10.0)
        nm = np.clip(np.log(D / 11.0) / math.log(130 / 11.0), 0, 1)
        T = 0.35 + 2.15 * nm + 0.45 * (soft_noise(H, W, 16, 12, 5) - 0.5) * 2
        self.save(f'T{k}', np.clip(np.where(s.al > 0.5, T, 2.4), 0.1, 2.9).astype(np.float32))
        near, far, limit = step.get('height', (0.30, 0.90, 45))
        f = self.plan.CAMERA['lens'] / 36 * W
        self.save(f'A{k}', np.clip(f / D * np.where(D > limit, far, near), 4 * self.px, 75 * self.px).astype(np.float32))

    def colour(self, step):
        W, H = self.W, self.H
        look = dict(exp=step.get('exposure', 1.16), sat=step.get('saturation', 1.14))
        s = self.stage('colour')
        full = neutral(s.rgb, s.al, s.mist, **look)
        self.save('colour', full)
        ids, cov = s.ranks[0]  # strongest object in every pixel, so that things can be painted one by one
        names = sorted(s.ids)
        lut = {int(s.ids[n]): j + 1 for j, n in enumerate(names)}
        u, inv = np.unique(ids, return_inverse=True)
        self.save('idx', np.array([lut.get(int(x), 0) for x in u], np.uint16)[inv].reshape(H, W))
        json.dump(names, open(self.path('names.json'), 'w'))
        if step.get('before'):
            x0, x1, y0, y1 = step['before']
            b = self.stage('bare')
            h, w = b.al.shape
            X, Y = int(round(x0 * W)), int(round((1 - y1) * H))
            pic = neutral(b.rgb, b.al, b.mist, y0=Y / H, y1=(Y + h) / H, **look)
            e = max(4, int(12 * self.px))
            f = np.zeros((h, w), np.float32)
            f[e:-e, (0 if X == 0 else e) : (w if X + w >= W - 2 else -e)] = 1
            f = cv2.GaussianBlur(f, (0, 0), max(1, 4 * self.px))[..., None]
            if X == 0:
                f[e + 2 : -e - 2, : e + 2] = 1
            R = full[Y : Y + h, X : X + w]
            bare = full.copy()
            bare[Y : Y + h, X : X + w] = (pic[: R.shape[0], : R.shape[1]] * f + R * (1 - f)).astype(np.uint8)
            self.save('bare', bare)

    def light(self):
        """the final render in three states: sunlight only, plus sky, plus mist"""
        rgb, al, mist = read(final_render(self.plan))
        take_out(rgb, al, [q['box'] for q in self.plan.FLOATERS], self.plan.U)
        L = Look(self.plan, al.shape[1], al.shape[0])
        self.save('sun', L.finish(rgb, al, mist, sky='plain', haze=False, smoke=False, birds=False))
        self.save('sky', L.finish(rgb, al, mist, haze=False, smoke=False, birds=False))
        self.save('mist', L.finish(rgb, al, mist, smoke=False, birds=False))

    def run(self, only=None):
        for n, _, s in self.steps:
            if only and str(n) not in only:
                continue
            {'land': lambda: self.land(), 'pop': lambda: self.pop(n, s), 'spread': lambda: self.spread(n, s)}[s['kind']]()
        for s in self.plan.STEPS:
            if s['kind'] == 'colour' and (not only or 'colour' in only):
                self.colour(s)
        if not only or 'light' in only:
            self.light()


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('--scale', type=float)
    a.add_argument('--only')
    a = a.parse_args()
    Prep(open_project(a.project, a.scale)).run(a.only.split(',') if a.only else None)
    print('film material ready', flush=True)

"""Soundtrack for the build video, synthesised from the plan: every thing that lands plays a note on the beat.

  python kit/music.py <project> [--scale S]      -> work/sound.wav

plan.SOUND can change it: root (midi note of the drone), scale (semitones), drum=False, drone=False, flute=False.
Per thing in plan.STEPS: note = step in the scale, sound = one of the keys of LANDING below, or 'none'.
"""

import argparse
import os
import pickle
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from project import build_steps, open_project, timeline, work

SR = 48000
rg = np.random.default_rng(7)


# ---------------------------------------------------------------- tools
def hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def clock(d):
    return np.arange(int(d * SR)) / SR


def filt(x, lo=None, hi=None, order=2):
    kind, f = ('band', [lo, hi]) if lo and hi else ('high', lo) if lo else ('low', hi)
    return sosfilt(butter(order, f, kind, fs=SR, output='sos'), x)


def hiss(n):
    return rg.normal(0, 1, n)


# ---------------------------------------------------------------- instruments (each returns mono samples)
def santoor(m, d=1.7, bright=1.0):
    """struck string: two slightly detuned courses, quick bright partials, a wooden tick"""
    t, f, x = clock(d), hz(m), 0
    for det in (-0.0009, 0.0011):
        for n, a in (
            (1, 1.0),
            (2, 0.55 * bright),
            (3, 0.34 * bright),
            (4, 0.20 * bright),
            (5, 0.13 * bright),
            (6, 0.07 * bright),
            (8, 0.04 * bright),
        ):
            fn = f * (1 + det) * n * np.sqrt(1 + 0.00016 * n * n)
            if fn < 15000:
                x = x + a * np.sin(2 * np.pi * fn * t + rg.uniform(0, 6.28) * 0.2) * np.exp(-t * (1.9 + 1.25 * n) * (f / 300) ** 0.35)
    x = x * 0.5 + filt(hiss(len(t)), 1500, 6000) * np.exp(-t * 420) * 0.5
    return x * (1 - np.exp(-t * 1600)) * np.minimum(1, (d - t) / 0.05) * 0.30


def mallet(m, d=0.7):
    t, f = clock(d), hz(m)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 7.5) + 0.30 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 22)
    return (x + 0.10 * np.sin(2 * np.pi * f * 9.2 * t) * np.exp(-t * 48)) * (1 - np.exp(-t * 900)) * 0.42


def thump(f0=118, f1=58, d=0.42):
    t = clock(d)
    f = f1 + (f0 - f1) * np.exp(-t * 26)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11) * (1 - np.exp(-t * 700)) * 0.62


def clay(m, d=0.24):
    t, f = clock(d), hz(m)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 30) + 0.5 * np.sin(2 * np.pi * f * 2.42 * t) * np.exp(-t * 44)
    return (x + filt(hiss(len(t)), 900, 4000) * np.exp(-t * 160) * 0.25) * (1 - np.exp(-t * 2500)) * 0.40


def wood(f=460, d=0.14):
    t = clock(d)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 48) + 0.6 * np.sin(2 * np.pi * f * 2.7 * t) * np.exp(-t * 70)
    return (x + filt(hiss(len(t)), 700, 5000) * np.exp(-t * 190) * 0.4) * 0.36


def bell(m, d=3.2, g=1.0):
    t, f, x = clock(d), hz(m), 0
    for r, a, k in (
        (0.5, 0.35, 0.9),
        (1, 1, 1.3),
        (1.19, 0.45, 1.8),
        (1.5, 0.28, 2.2),
        (2, 0.55, 2.4),
        (2.74, 0.30, 3.4),
        (3.0, 0.22, 3.9),
        (4.07, 0.16, 5.5),
        (5.4, 0.08, 8),
    ):
        x = x + a * np.sin(2 * np.pi * f * r * t + rg.uniform(0, 1)) * np.exp(-t * k)
    return x * (1 - np.exp(-t * 1200)) * np.minimum(1, (d - t) / 0.2) * 0.16 * g


def breath(d, lo, hi, attack, release):
    """filtered noise: wind, brush strokes, rustling"""
    t = clock(d)
    return filt(hiss(len(t)), lo, hi) * np.clip(t / attack, 0, 1) ** 1.6 * np.clip((d - t) / release, 0, 1) ** 1.6


def chirp(f0, f1, d):
    t = clock(d)
    u = t / d
    f = f0 + (f1 - f0) * u + 260 * np.sin(2 * np.pi * u * 1.5)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * u) ** 1.4 * 0.10


def drone(m, d=4.6):
    """tanpura-like string: harmonics light up from the top down, which gives the buzzing bloom"""
    t, f, x = clock(d), hz(m), 0
    for n in range(1, 26):
        if f * n > 9000:
            break
        centre = 2.4 + 7 * np.exp(-t * 1.5)
        a = np.exp(-(((np.log(n) - np.log(centre)) / 0.55) ** 2)) * 0.40 + 0.60 / n
        x = x + a * np.sin(2 * np.pi * f * n * (1 + rg.normal(0, 0.00025)) * t + rg.uniform(0, 6.28)) * np.exp(-t * (0.55 + 0.035 * n))
    return x * (1 - np.exp(-t * 90)) * np.clip((d - t) / 0.8, 0, 1) * 0.036


def pad(notes, d, attack, release):
    t, x = clock(d), 0
    for m in notes:
        for det in (-0.0025, 0, 0.0028):
            for n, a in ((1, 1), (2, 0.35), (3, 0.16), (4, 0.07)):
                x = x + a * np.sin(2 * np.pi * hz(m) * (1 + det) * n * t + rg.uniform(0, 6.28))
    return x * np.clip(t / attack, 0, 1) ** 1.5 * np.clip((d - t) / release, 0, 1) ** 1.3 * 0.016


def flute(notes, g=0.45):
    """notes: (midi, seconds); glides between notes, breath, gentle vibrato"""
    d = sum(q for _, q in notes)
    t = clock(d + 0.5)
    f, a, p = np.zeros(len(t)), np.zeros(len(t)), 0.0
    for m, q in notes:
        i0, i1 = int(p * SR), int((p + q) * SR)
        u = np.arange(i1 - i0) / SR
        f[i0:i1], a[i0:i1] = m, (1 - 0.22 * np.exp(-u * 16)) * (1 - 0.20 * u / q)
        p += q
    f[int(p * SR) :] = notes[-1][0]

    def smooth(x, s, mode):
        k = np.hanning(int(s * SR))
        return np.convolve(np.pad(x, len(k) // 2, mode), k / k.sum(), 'valid')[: len(t)]

    f, a = smooth(f, 0.085, 'edge'), smooth(a, 0.06, 'constant')
    vib = 0.176 * np.sin(2 * np.pi * 5.1 * t) * np.clip(a, 0, 1)
    ph = 2 * np.pi * np.cumsum(hz(f + vib)) / SR
    x = np.sin(ph) + 0.28 * np.sin(2 * ph + 0.4) + 0.12 * np.sin(3 * ph + 0.9) + 0.04 * np.sin(4 * ph)
    return (x * (1 + 0.05 * np.sin(2 * np.pi * 5.1 * t + 1)) + filt(hiss(len(t)), 900, 4200) * 0.055) * a * g * 0.30


def drum(stroke, m):
    """hand drum; m = pitch of the small head"""
    f = hz(m)
    if stroke == 'ge':  # low head, bent by the palm
        t = clock(0.5)
        q = 82 + 22 * np.exp(-t * 14) + 9 * np.clip((t - 0.10) / 0.2, 0, 1)
        return np.sin(2 * np.pi * np.cumsum(q) / SR) * np.exp(-t * 7.5) * (1 - np.exp(-t * 500)) * 0.36
    if stroke == 'na':  # ringing edge
        t = clock(0.34)
        x = sum(a * np.sin(2 * np.pi * f * n * t) * np.exp(-t * k) for n, a, k in ((1, 0.35, 14), (2, 1.0, 15), (3, 0.5, 19), (4, 0.3, 26)))
        return (x + filt(hiss(len(t)), 1800, 7000) * np.exp(-t * 260) * 0.7) * (1 - np.exp(-t * 2500)) * 0.15
    if stroke == 'tin':  # soft open tone
        t = clock(0.5)
        x = np.sin(2 * np.pi * f * t) * np.exp(-t * 7.5) + 0.5 * np.sin(4 * np.pi * f * t) * np.exp(-t * 11)
        return x * (1 - np.exp(-t * 1500)) * 0.16
    t = clock(0.09)  # 'ke': dry slap
    return filt(hiss(len(t)), 250, 1700) * np.exp(-t * 85) * 0.22


# ---------------------------------------------------------------- arrangement
class Music:
    def __init__(self, plan):
        self.plan = plan
        self.start, self.total, self.grid = timeline(plan)
        self.S = {**dict(root=50, scale=(0, 2, 4, 7, 9), drum=True, drone=True, flute=True), **plan.SOUND}
        self.beat = 60 / plan.VIDEO['bpm']
        n = int(self.total * SR)
        self.n, self.dry = n, np.zeros((n + SR * 4, 2))
        self.wet = np.zeros_like(self.dry)

    def deg(self, i):
        """i-th step of the scale above the root"""
        s = self.S['scale']
        return self.S['root'] + 12 * (i // len(s)) + s[i % len(s)]

    def put(self, x, t, g=1.0, pan=0.0, room=0.25):
        i = int(round(t * SR))
        if 0 <= i < self.n:
            n, a = min(len(x), len(self.dry) - i), (pan + 1) * np.pi / 4
            L = np.stack([np.cos(a) * x[:n], np.sin(a) * x[:n]], 1) * g * 1.2
            self.dry[i : i + n] += L
            self.wet[i : i + n] += L * room

    # ------------------------------------------------------------ one sound per landing
    def landing(self, q, t, people, W):
        note, pan = q.get('note'), float(np.clip((q['ax'] / W - 0.5) * 1.5, -0.75, 0.75))
        kind, big = q.get('sound') or 'string', q['area'] > 60000
        digits = ''.join(c for c in q['name'][len(q['thing']) :] if c.isdigit())
        nth = int(digits) if digits else 0  # which piece of a split thing
        put, deg = self.put, self.deg
        note = 5 + (len(q['name']) % 5) if note is None else note
        if kind == 'none':
            return
        if kind == 'temple bell':
            return put(bell(self.S['root'] + 24, 3.6), t, 0.95, pan, 0.55)
        if kind == 'ripple':
            return put(santoor(deg(8 + nth % 7), 0.7, 0.7), t, 0.26, pan, 0.35) if q['area'] > 1500 else None
        if kind == 'patter':
            return put(mallet(deg(10 + nth % 5), 0.35), t, 0.10, pan, 0.3)
        if kind == 'clay':
            return put(clay(deg(9 + nth % 6)), t, 0.62, pan, 0.2)
        if kind == 'whoosh':
            return put(breath(0.5, 500, 3500, 0.12, 0.35), t - 0.05, 0.10, pan, 0.3)
        if kind == 'light mallet':
            return put(mallet(deg(note), 0.4), t, 0.45, pan, 0.3)
        if kind == 'chord':
            for j, i in enumerate((5, 7, 8, 10)):
                put(santoor(deg(i), 1.9), t + 0.05 * j, 0.60, pan, 0.45)
            return
        if kind in ('mallet', 'cowbell'):
            put(mallet(deg(note), 0.75), t, 0.82, pan, 0.28)
            put(santoor(deg(note), 1.1, 0.6), t, 0.30, pan, 0.35)
            if kind == 'cowbell':
                put(bell(self.S['root'] + 36, 1.0, 0.5), t + 0.15, 0.55, pan, 0.3)
        else:
            put(santoor(deg(note), 1.7), t, 0.72, pan, 0.35)
            if kind == 'wood':
                put(wood(260 if big else 460), t, 0.55, pan, 0.15)
            if kind == 'bicycle bell':
                for j in range(3):
                    put(bell(93, 0.7, 0.6), t + 0.02 + 0.09 * j, 0.45, pan, 0.3)
        if big:
            put(thump(), t, 0.80, pan * 0.5, 0.12)

    # ------------------------------------------------------------ the whole piece
    def write(self, path):
        P, put, deg, S, total = self.plan, self.put, self.deg, self.S, self.total
        kinds, r = [s['kind'] for s in P.STEPS], S['root']
        at = lambda k, other=None: self.start[kinds.index(k)] if k in kinds else other
        bar = 4 * self.beat
        first = next((self.start[i] for i, k in enumerate(kinds) if k != 'opening'), 0.0)
        bright = at('light', at('sky', at('end', total)))  # where the mood opens up
        if S['drone']:
            t, i = first, 0
            while t < total - 2.6:
                g = 1.25 * min(1, (t - first + 0.6) / 3) * (1.15 if t > bright else 1.0)
                put(drone((r - 5, r, r, r - 12)[i % 4]), t, g, (-0.25, 0.2, -0.1, 0.0)[i % 4], 0.35)
                t += (0.9, 0.9, 0.9, 2.1)[i % 4]
                i += 1
        if S['drum'] and 'pop' in kinds:  # keherva, eight strokes to the bar, from the first pop until the light changes
            t0, paint, b = at('pop'), at('colour', -99.0), 0
            while t0 + b * bar < bright - 0.1:
                t, vol = t0 + b * bar, 0.80 if b == 0 else 1.20
                vol *= 0.55 if paint + 0.5 < t < paint + 2.6 else 1.0
                for j, s in enumerate(('dha', 'ge', 'na', 'tin', 'na', 'ke', 'dhin', 'na')):
                    q = t + j * bar / 8 + rg.normal(0, 0.004)
                    if q > bright - 0.15:
                        break
                    if s in ('dha', 'dhin', 'ge'):
                        put(drum('ge', r + 12) * (0.7 if s == 'ge' else 1.0), q, vol, -0.12, 0.10)
                    if s in ('dha', 'na'):
                        put(drum('na', r + 12) * (1.0 if s == 'dha' else 0.75), q, vol, 0.16, 0.16)
                    if s in ('tin', 'dhin'):
                        put(drum('tin', r + 12), q, vol, 0.16, 0.18)
                    if s == 'ke':
                        put(drum('ke', r + 12), q, vol, -0.1, 0.1)
                b += 1
        for i, s in enumerate(P.STEPS):
            t0, secs = self.start[i], s['secs']
            if s['kind'] == 'opening':
                for j, q in enumerate((0, 3, 5, 7, 8)):
                    put(santoor(deg(q), 2.2), t0 + 0.02 + j * 0.035, 0.75, -0.4 + 0.2 * j, 0.4)
                hold = s.get('hold', secs / 2)
                for j in range(8):
                    put(santoor(deg(14 - j), 0.8), t0 + hold + j * (secs - hold) / 8, 0.55, 0.5 - j * 0.13, 0.35)
            elif s['kind'] == 'land':
                put(breath(1.7, 180, 1400, 0.7, 0.9), t0 + 0.05, 0.10, -0.1, 0.4)
                for j, q in enumerate((0, 3, 5, 7)):
                    put(santoor(deg(q), 1.6), t0 + self.beat * (1 + j), 0.55, -0.3 + 0.2 * j, 0.4)
            elif s['kind'] == 'pop':
                n = next(k for k, j, _ in build_steps(P) if j == i)
                cuts = pickle.load(open(work(P, 'cache', f'cuts{n}.pkl'), 'rb'))
                for q in sorted(cuts, key=lambda q: q['t']):
                    self.landing(q, t0 + q['t'] + 0.06, None, P.W)
            elif s['kind'] == 'spread':
                put(breath(min(3.0, secs), 1800, 9000, 1.3, 1.4), t0 + 0.2, 0.085, 0.1, 0.4)
                for j in range(12):
                    put(santoor(deg(5 + (j * 3) % 8), 0.9, 0.7), t0 + 0.45 + j * (secs - 0.9) / 12, 0.30, -0.6 + 0.11 * j, 0.4)
            elif s['kind'] == 'colour':
                for q in (0, 3, 5):
                    put(santoor(deg(q), 2.4), t0 + self.beat, 0.50, 0, 0.4)
                if s.get('before'):
                    for j, q in enumerate((5, 7, 8, 7, 9, 8, 10, 9, 11, 10, 12)):
                        put(breath(0.17, 1500, 6500, 0.05, 0.11), t0 + 1.05 + j * self.grid, 0.085, -0.35 + 0.05 * (j % 5), 0.2)
                        put(santoor(deg(q), 0.8, 0.8), t0 + 1.05 + j * self.grid, 0.34, -0.3, 0.4)
                run = t0 + s.get('begin', 2.75) + 0.25
                for j in range(16):
                    put(santoor(deg(j), 1.3), run + j * self.grid, 0.40 + 0.012 * j, -0.55 + 0.07 * j, 0.45)
                for j, q in enumerate((5, 7, 8, 10, 12)):
                    put(santoor(deg(q), 2.6), run + 16 * self.grid + j * 0.04, 0.55, -0.3 + 0.15 * j, 0.5)
            elif s['kind'] in ('light', 'sky', 'end'):
                chord = (0, 3, 6, 8) if s['kind'] == 'sky' else (0, 3, 5, 7)
                d = min(secs + 3.0, total - t0 + 0.1)
                if d > 3:
                    put(
                        pad([deg(q) for q in chord], d, 2.0, min(3.0, d / 2)),
                        t0 - 0.1,
                        0.95,
                        {'light': -0.2, 'sky': 0.2}.get(s['kind'], 0),
                        0.4,
                    )
                if s['kind'] == 'light':
                    put(bell(r + 12, 4.0), t0 + 0.3, 0.55, -0.5, 0.6)
                if s['kind'] != 'light' and P.LOOK.get('birds'):
                    for c in (t0 + secs * 0.2, t0 + secs * 0.5):
                        p, f = rg.uniform(-0.7, 0.7), rg.uniform(2900, 3900)
                        for j in range(rg.integers(3, 6)):
                            put(
                                chirp(f * rg.uniform(0.95, 1.1), f * rg.uniform(1.05, 1.35), rg.uniform(0.06, 0.11)),
                                c + j * rg.uniform(0.13, 0.17),
                                0.72,
                                p,
                                0.5,
                            )
        if S['flute']:  # three phrases in beats; the last ones that fit are played so that the final note closes the film
            A, B = [(7, 2), (8, 1), (9, 3)], [(10, 3), (9, 1), (8, 2), (7, 1), (8, 1), (7, 1), (6, 3)]
            C = [(7, 1), (6, 1), (5, 5)]
            for tune in (A + B + C, B + C, C):
                t0 = total - sum(q for _, q in tune) * self.beat
                if t0 >= bright + self.beat - 0.01 or tune is C:
                    put(flute([(deg(m), q * self.beat) for m, q in tune]), max(t0, 0), 1.0, 0.12, 0.55)
                    break
        for j, q in enumerate((-5, 0, 3, 5, 7, 10)):
            put(santoor(r - 12 if q < 0 else deg(q), 3.2), total - 5 * self.beat + j * 0.045, 0.55, -0.4 + 0.16 * j, 0.55)
        # the room, then a gentle limit
        t = clock(2.3)
        ir = np.stack([filt(filt(hiss(len(t)), 260), None, 6800) * np.exp(-t * 3.3) for _ in range(2)], 1)
        ir[: int(0.012 * SR)] = 0
        ir /= np.sqrt((ir**2).sum(0))
        rev = np.stack([fftconvolve(self.wet[:, c], ir[:, c])[: len(self.dry)] for c in (0, 1)], 1)
        x = (self.dry + rev * 0.95)[: self.n]
        x = np.stack([filt(x[:, c], 32) for c in (0, 1)], 1)
        x = np.tanh(x * 1.5) / 1.5
        t = np.arange(self.n) / SR
        x *= np.minimum(1, np.minimum(t / 0.01, (total - t) / 1.1))[:, None]
        x *= 0.69 / np.abs(x).max()  # peaks near -3 dB leave room for the audio encoder
        with wave.open(path, 'wb') as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
        print('sound', path, '%.1f s' % total, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('--scale', type=float)
    a = a.parse_args()
    plan = open_project(a.project, a.scale)
    Music(plan).write(work(plan, 'sound.wav'))

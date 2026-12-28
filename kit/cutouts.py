"""Reads the stage renders: neutral grading, and exact masks of single objects (cryptomatte)."""

import json
import re

import cv2
import numpy as np
import OpenEXR


def lin(h):
    c = np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def enc(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-7) ** (1 / 2.4) - 0.055)


PAPER = ('#DDE3E6', '#F6EFE4')  # backdrop: top, horizon


def paper(H, W, y0=0.0, y1=1.0):
    top, low = (lin(q) for q in PAPER)
    t = np.clip(np.linspace(y0, y1, H, dtype=np.float32)[:, None, None] / 0.34, 0, 1) ** 1.2
    return np.broadcast_to(top * (1 - t) + low * t, (H, W, 3)).astype(np.float32)


def grain(H, W):
    """a little noise keeps the pale backdrop from banding in the video"""
    return np.random.default_rng(5).normal(0, 1.1 / 255, (H, W, 1)).astype(np.float32)


def neutral(rgb, al, mist, exp=1.0, haze=0.0021, sat=1.0, y0=0.0, y1=1.0):
    """plain studio look for the clay and flat-light stages"""
    H, W = al.shape
    x, k = rgb * exp, 0.72
    x = np.where(x > k, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k))), x)  # soft shoulder
    hz = np.minimum((1 - np.exp(-np.maximum(mist * 1400 - 10, 0) * haze)) * 0.95, 0.86)[..., None]
    a = al[..., None]
    s = enc(x * (1 - hz) + lin(PAPER[1]) * hz * a + paper(H, W, y0, y1) * (1 - a)) + grain(H, W) * (1 - 0.7 * a)
    if sat != 1:
        Y = (s * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
        s = Y + (s - Y) * sat
    b = (np.clip(s, 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.addWeighted(b, 1.22, cv2.GaussianBlur(b, (0, 0), 1.0), -0.22, 0)


class Stage:
    """one stage render: picture passes plus object masks"""

    def __init__(self, path):
        F = OpenEXR.File(path, separate_channels=True)
        self.ch = {}
        for p in F.parts:
            self.ch.update(p.channels)
        g = lambda s: self.ch[[n for n in self.ch if n.endswith(s)][0]].pixels.astype(np.float32)
        self.rgb = np.stack([g('Combined.R'), g('Combined.G'), g('Combined.B')], -1)
        self.al, self.mist = np.clip(g('Combined.A'), 0, 1), np.clip(g('Mist.Z'), 0, 1)
        man = next((str(v) for k, v in F.parts[0].header.items() if k.endswith('/manifest')), '{}')
        self.ids = {k: np.uint32(int(v, 16)) for k, v in json.loads(man).items()}
        self._ranks = None

    @property
    def ranks(self):
        """[(object id, coverage)] per pixel, strongest first"""
        if self._ranks is None:
            self._ranks = []
            for l in range(3):
                g = lambda c: np.ascontiguousarray(self.ch[f'ViewLayer.CryptoObject{l:02d}.{c}'].pixels)
                self._ranks += [(g('r').view(np.uint32), g('g')), (g('b').view(np.uint32), g('a'))]
        return self._ranks

    def mask(self, pattern):
        """how much of each pixel is covered by objects whose name matches"""
        ids = np.array([v for k, v in self.ids.items() if re.match(pattern, k)], np.uint32)
        m = np.zeros(self.al.shape, np.float32)
        if len(ids):
            for i, c in self.ranks:
                m += np.where(np.isin(i, ids), c, 0)
        return np.clip(m, 0, 1)

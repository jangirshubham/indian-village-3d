"""Folk-style motifs for the front wall and a rangoli for the yard, drawn with cairo (own designs)."""

import cairocffi as cairo, math, numpy as np, os

rs = np.random.default_rng(3)


def wall(path, W=6.0, H=2.35, ppm=420, door=(-0.35, 1.0, 1.85), win=(1.62, 1.18, 0.78, 0.78)):
    sf = cairo.ImageSurface(cairo.FORMAT_RGB24, int(W * ppm), int(H * ppm))
    c = cairo.Context(sf)
    c.set_source_rgb(0, 0, 0)
    c.paint()
    c.translate(W * ppm / 2, H * ppm)
    c.scale(ppm, -ppm)  # metres, origin at wall centre / floor
    c.set_source_rgb(1, 1, 1)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    lw = 0.022

    def line(*p, w=lw):
        c.set_line_width(w)
        c.move_to(*p[0])
        [c.line_to(*q) for q in p[1:]]
        c.stroke()

    def dot(x, y, r):
        c.arc(x, y, r, 0, 7)
        c.fill()

    def ring(x, y, r, w=lw):
        c.set_line_width(w)
        c.new_sub_path()
        c.arc(x, y, r, 0, 7)
        c.stroke()

    def tri(a, b, d):
        c.move_to(*a)
        c.line_to(*b)
        c.line_to(*d)
        c.close_path()
        c.fill()

    # --- lower border: zigzag of filled triangles between two lines
    for z in (0.52, 0.74):
        line((-3.1, z), (3.1, z), w=0.028)
    n = 46
    for i in range(n):
        x = -3 + 6 * i / n
        w = 6 / n
        tri((x, 0.545), (x + w, 0.545), (x + w / 2, 0.70))
    for i in range(n * 1):
        dot(-3 + 6 * (i + 0.5) / n, 0.45, 0.017)
    # --- upper border
    line((-3.1, 2.12), (3.1, 2.12), w=0.026)
    for i in range(40):
        x = -3 + 6 * (i + 0.5) / 40
        c.set_line_width(0.018)
        c.new_sub_path()
        c.arc(x, 2.12, 0.062, math.pi, 2 * math.pi)
        c.stroke()
        dot(x, 2.12 - 0.095, 0.014)
    # --- door surround
    dx, dw, dh = door
    for e, w in ((0.13, 0.03), (0.30, 0.03)):
        line((dx - dw / 2 - e, 0.0), (dx - dw / 2 - e, dh + e), (dx + dw / 2 + e, dh + e), (dx + dw / 2 + e, 0.0), w=w)
    for i in range(17):
        z = 0.06 + i * 0.118
        for sx in (-1, 1):
            dot(dx + sx * (dw / 2 + 0.215), z, 0.028)
    for i in range(11):
        dot(dx - dw / 2 - 0.215 + i * (dw + 0.43) / 10, dh + 0.215, 0.028)
    # --- window surround with petals
    wx, wz, ww, wh = win
    e = 0.12
    c.set_line_width(0.028)
    c.rectangle(wx - ww / 2 - e, wz - wh / 2 - e + 0.0, ww + 2 * e, wh + 2 * e)
    c.stroke()
    m = 8
    for i in range(m):
        t = (i + 0.5) / m
        for sx in (-1, 1):
            zc = wz - wh / 2 - e + t * (wh + 2 * e)
            xc = wx + sx * (ww / 2 + e)
            a = 0 if sx > 0 else math.pi
            c.set_line_width(0.018)
            c.new_sub_path()
            c.arc(xc, zc, 0.055, a - math.pi / 2, a + math.pi / 2)
            c.stroke()
        xc = wx - ww / 2 - e + t * (ww + 2 * e)
        c.new_sub_path()
        c.arc(xc, wz + wh / 2 + e, 0.055, 0, math.pi)
        c.stroke()
    # --- dancers in a ring (left panel)
    cx, cz, rad = -2.05, 1.42, 0.47
    ring(cx, cz, 0.10)
    ring(cx, cz, 0.17, 0.016)
    for i in range(12):
        a = i * math.pi / 6
        line((cx + 0.2 * math.cos(a), cz + 0.2 * math.sin(a)), (cx + 0.255 * math.cos(a), cz + 0.255 * math.sin(a)), w=0.02)
    nd = 11
    for i in range(nd):
        a = 2 * math.pi * i / nd + 0.2
        c.save()
        c.translate(cx + rad * math.cos(a), cz + rad * math.sin(a))
        c.rotate(a - math.pi / 2)
        tri((-0.055, 0.075), (0.055, 0.075), (0, 0))
        tri((-0.045, -0.07), (0.045, -0.07), (0, 0.01))
        dot(0, 0.125, 0.026)
        line((0, 0.08), (0, 0.10), w=0.014)
        line((-0.05, 0.07), (-0.13, 0.03), w=0.013)
        line((0.05, 0.07), (0.13, 0.03), w=0.013)
        line((-0.022, -0.07), (-0.04, -0.15), w=0.013)
        line((0.022, -0.07), (0.05, -0.145), w=0.013)
        c.restore()
    # --- plant with birds between door and window
    px = 0.78
    line((px, 0.80), (px, 1.86), w=0.026)
    for k, z in enumerate(np.linspace(0.95, 1.78, 7)):
        L = 0.24 * (1 - 0.55 * k / 7)
        for sx in (-1, 1):
            line((px, z), (px + sx * L, z + 0.12), w=0.016)
            for q in (0.45, 0.75, 1.0):
                dot(px + sx * L * q, z + 0.12 * q + 0.035, 0.019)
    dot(px, 1.92, 0.035)
    # --- right panel: sun and two birds
    sx0, sz0 = 2.62, 1.72
    dot(sx0, sz0, 0.085)
    ring(sx0, sz0, 0.125, 0.016)
    for i in range(14):
        a = i * 2 * math.pi / 14
        line((sx0 + 0.155 * math.cos(a), sz0 + 0.155 * math.sin(a)), (sx0 + 0.215 * math.cos(a), sz0 + 0.215 * math.sin(a)), w=0.018)
    for bx, bz, d in ((2.55, 1.18, 1), (2.74, 0.95, -1)):
        c.save()
        c.translate(bx, bz)
        c.scale(d, 1)
        c.move_to(-0.13, 0.05)
        c.curve_to(-0.05, -0.07, 0.06, -0.05, 0.08, 0.05)
        c.curve_to(0.09, 0.11, 0.14, 0.10, 0.15, 0.07)
        c.curve_to(0.12, 0.15, 0.05, 0.14, 0.04, 0.07)
        c.curve_to(0, 0.05, -0.06, 0.06, -0.13, 0.05)
        c.fill()
        for q in (-0.17, -0.2, -0.22):
            line((-0.10, 0.03), (q, 0.03 + (q + 0.2) * 2.2), w=0.013)
        c.restore()
    # a few loose dots
    for x, z in ((-2.8, 1.95), (-2.8, 0.92), (-1.3, 1.95), (-1.3, 0.92), (1.12, 1.95)):
        dot(x, z, 0.03)
        for i in range(6):
            dot(x + 0.06 * math.cos(i * math.pi / 3), z + 0.06 * math.sin(i * math.pi / 3), 0.013)
    sf.write_to_png(path)
    return path


def rangoli(path, n=900):
    sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, n, n)
    c = cairo.Context(sf)
    c.translate(n / 2, n / 2)
    c.scale(n / 2, n / 2)

    def petals(k, r0, r1, w, col, off=0.0):
        c.set_source_rgba(*col)
        for i in range(k):
            c.save()
            c.rotate(2 * math.pi * (i + off) / k)
            c.move_to(r0, 0)
            c.curve_to(r0 + (r1 - r0) * 0.35, w, r0 + (r1 - r0) * 0.75, w * 0.8, r1, 0)
            c.curve_to(r0 + (r1 - r0) * 0.75, -w * 0.8, r0 + (r1 - r0) * 0.35, -w, r0, 0)
            c.fill()
            c.restore()

    def ring(r, w, col):
        c.set_source_rgba(*col)
        c.set_line_width(w)
        c.arc(0, 0, r, 0, 7)
        c.stroke()

    white = (1, 0.98, 0.94, 1)
    pink = (0.86, 0.12, 0.38, 1)
    yel = (0.98, 0.72, 0.08, 1)
    grn = (0.18, 0.55, 0.25, 1)
    org = (0.95, 0.42, 0.08, 1)
    petals(16, 0.60, 0.96, 0.085, pink)
    petals(16, 0.66, 0.90, 0.045, white)
    petals(16, 0.62, 0.84, 0.04, grn, 0.5)
    ring(0.60, 0.035, white)
    petals(8, 0.10, 0.56, 0.16, yel)
    petals(8, 0.18, 0.48, 0.085, org)
    petals(8, 0.3, 0.57, 0.05, pink, 0.5)
    ring(0.14, 0.03, white)
    c.set_source_rgba(*pink)
    c.arc(0, 0, 0.09, 0, 7)
    c.fill()
    c.set_source_rgba(*white)
    for i in range(32):
        a = i * math.pi / 16
        c.arc(0.985 * math.cos(a), 0.985 * math.sin(a), 0.013, 0, 7)
        c.fill()
    sf.write_to_png(path)
    return path

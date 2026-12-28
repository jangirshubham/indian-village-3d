"""Procedural materials. Most take their base colour from the mesh, so one material serves many objects."""

from toolkit import *


def m_mud():
    """hand-plastered mud wall; colour from vertex colours"""

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        n1 = s.noise(o, 1.3, 5, 0.6)
        n2 = s.noise(o, 9, 6, 0.65)
        n3 = s.noise(o, 60, 3, 0.6)
        col = s.mix(s.ramp(n1, [(0.35, 0.0), (0.7, 0.55)]), c, s.hsv(c, 0.5, 0.92, 1.28))
        col = s.mix(s.ramp(n2, [(0.4, 0.0), (0.75, 0.45)]), col, s.hsv(c, 0.495, 1.08, 0.68))
        # straw flecks in the plaster
        fl = s.noise(s.map(o, (18, 18, 90)), 3.0, 2, 0.5)
        col = s.mix(s.ramp(fl, [(0.66, 0.0), (0.72, 0.5)]), col, srgb('#D8BC86'))
        h = s.math('ADD', s.math('MULTIPLY', n2, 0.7), s.math('MULTIPLY', n3, 0.25))
        return s.bsdf(col, 0.95, s.bump(h, 0.55, 0.035), 0.1)

    return material('mud', b)


def m_art(img_path, W, H, x0, z0, name='art', base=None):
    """mud wall with a painted white motif taken from an image, front face only"""
    img = bpy.data.images.load(img_path)
    img.colorspace_settings.name = 'Non-Color'

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        n1 = s.noise(o, 1.3, 5, 0.6)
        n2 = s.noise(o, 9, 6, 0.65)
        n3 = s.noise(o, 60, 3, 0.6)
        col = s.mix(s.ramp(n1, [(0.35, 0.0), (0.7, 0.55)]), c, s.hsv(c, 0.5, 0.92, 1.28))
        col = s.mix(s.ramp(n2, [(0.4, 0.0), (0.75, 0.45)]), col, s.hsv(c, 0.495, 1.08, 0.68))
        p = s.sep(o)
        # hand-drawn wobble
        wob = s.math('MULTIPLY', s.math('SUBTRACT', s.noise(o, 5, 2), 0.5), 0.05)
        u = s.math('DIVIDE', s.math('SUBTRACT', s.math('ADD', p[0], wob), x0), W)
        v = s.math('DIVIDE', s.math('SUBTRACT', s.math('ADD', p[2], wob), z0), H)
        t = s.n('ShaderNodeTexImage', extension='CLIP', interpolation='Cubic')
        t.image = img
        s.set(t.inputs[0], s.comb(u, v, 0.0))
        ny = s.sep(s.n('ShaderNodeTexCoord').outputs['Normal'])[1]
        mask = s.math('MULTIPLY', t.outputs[0], s.math('LESS_THAN', ny, -0.6))
        worn = s.ramp(s.noise(o, 14, 5, 0.7), [(0.36, 0.35), (0.52, 1.0)])
        mask = s.math('MULTIPLY', mask, worn)
        col = s.mix(mask, col, srgb('#F6EBDA'))
        h = s.math('ADD', s.math('MULTIPLY', n2, 0.7), s.math('MULTIPLY', n3, 0.25))
        return s.bsdf(col, 0.95, s.bump(h, 0.5, 0.03), 0.1)

    return material(name, b)


def m_plaster(name, top, dado=None, dado_h=0.75, trim=None, stain=0.55):
    """lime-washed / painted plaster with rain streaks and a painted dado band (object z)"""

    def b(s):
        o = s.obj()
        p = s.sep(o)
        n1 = s.noise(o, 1.1, 5, 0.6)
        n2 = s.noise(o, 7, 6, 0.65)
        n3 = s.noise(o, 45, 3, 0.6)
        streak = s.noise(s.map(o, (5.5, 5.5, 0.5)), 1.6, 5, 0.62)
        base = srgb(top) if isinstance(top, str) else top
        if dado:
            edge = s.math('ADD', p[2], s.math('MULTIPLY', s.math('SUBTRACT', n2, 0.5), 0.05))
            base = s.mix(s.math('GREATER_THAN', edge, dado_h), srgb(dado), base)
            if trim:
                inb = s.math('MULTIPLY', s.math('GREATER_THAN', edge, dado_h - 0.035), s.math('LESS_THAN', edge, dado_h + 0.035))
                base = s.mix(inb, base, srgb(trim))
        col = s.mix(s.ramp(n1, [(0.35, 0.0), (0.75, 0.5)]), base, s.hsv(base, 0.5, 0.85, 1.12))
        col = s.mix(s.math('MULTIPLY', s.ramp(streak, [(0.48, 0.0), (0.78, 1.0)]), stain), col, srgb('#8A7258'))
        low = s.ramp(s.math('ADD', p[2], s.math('MULTIPLY', n2, 0.5)), [(0.22, 0.75), (0.62, 0.0)])
        col = s.mix(low, col, srgb('#A27C55'))
        h = s.math('ADD', s.math('MULTIPLY', n2, 0.5), s.math('MULTIPLY', n3, 0.3))
        return s.bsdf(col, 0.9, s.bump(h, 0.3, 0.02), 0.15)

    return material(name, b)


def m_vcol(name='vcol', rough=0.8, spec=0.25, var=0.12, bump=0.0, scale=30, sheen=False):
    """plain surface in the mesh's own colours; var = patchiness, bump and scale = its relief"""

    def b(s):
        c = s.attr('Col')
        n = s.noise(s.obj(), scale, 4, 0.6)
        col = s.mix(s.ramp(n, [(0.3, 0.0), (0.7, 1.0)]), s.hsv(c, 0.5, 1.02, 1 - var), s.hsv(c, 0.5, 0.98, 1 + var))
        nm = s.bump(n, bump, 0.02) if bump else None
        return s.bsdf(col, rough, nm, spec)

    return material(name, b)


def m_cloth():
    """vertex-coloured cloth with a little light passing through"""

    def b(s):
        c = s.attr('Col')
        n = s.noise(s.obj(), 18, 3, 0.6)
        col = s.mix(s.ramp(n, [(0.35, 0.0), (0.7, 1.0)]), s.hsv(c, 0.5, 1.05, 0.86), s.hsv(c, 0.5, 0.97, 1.12))
        return s.mixsh(0.22, s.bsdf(col, 0.75, s.bump(n, 0.25, 0.02), 0.2), s.trans(col))

    return material('cloth', b)


def m_straw():
    """dry straw, a shade per blade"""

    def b(s):
        c = s.attr('Col')
        r = s.island()
        col = s.mix(r, s.hsv(c, 0.495, 1.05, 0.74), s.hsv(c, 0.505, 0.92, 1.25))
        return s.mixsh(0.25, s.bsdf(col, 0.7, None, 0.25), s.trans(col))

    return material('straw', b)


def m_leaf(name='leaf', trans=0.42, hue=0.5, val=1.0, sat=1.0):
    """leaves: a shade per leaf, light shining through"""

    def b(s):
        c = s.hsv(s.attr('Col'), hue, sat, val)
        r = s.island()
        col = s.mix(r, s.hsv(c, 0.485, 1.0, 0.78), s.hsv(c, 0.515, 1.0, 1.28))
        tc = s.hsv(col, 0.475, 1.15, 1.7)
        return s.mixsh(trans, s.bsdf(col, 0.45, None, 0.35), s.trans(tc))

    return material(name, b)


def m_wood(name='wood', c1='#6B4A2F', c2='#9A7550', grain=(1, 1, 1), rough=0.75):
    """wood grain between two colours, multiplied by the mesh's own colours"""

    def b(s):
        o = s.map(s.obj(), grain)
        n = s.noise(s.map(o, (1, 9, 9)), 5, 5, 0.6)
        n2 = s.noise(o, 2.2, 3)
        c = s.attr('Col')
        col = s.mix(s.ramp(n, [(0.3, 0.0), (0.7, 1.0)]), srgb(c1), srgb(c2))
        col = s.mix(1.0, col, c, 'MULTIPLY')
        col = s.mix(s.ramp(n2, [(0.4, 0.0), (0.8, 0.35)]), col, srgb('#B7A48C'))
        return s.bsdf(col, rough, s.bump(n, 0.5, 0.01), 0.25)

    return material(name, b)


def m_paint(name, c, under='#8A6B4C', chip=0.6):
    """old painted timber / metal"""

    def b(s):
        o = s.obj()
        n = s.noise(s.map(o, (3, 3, 1)), 9, 6, 0.7)
        n2 = s.noise(o, 3, 4)
        col = s.mix(s.ramp(n2, [(0.3, 0.0), (0.75, 1.0)]), s.hsv(srgb(c), 0.5, 1.0, 0.82), s.hsv(srgb(c), 0.5, 0.9, 1.15))
        col = s.mix(s.ramp(n, [(chip, 0.0), (chip + 0.05, 0.9)]), col, srgb(under))
        return s.bsdf(col, 0.6, s.bump(n, 0.25, 0.01), 0.35)

    return material(name, b)


def m_clay():
    """fired clay tiles, a shade per tile"""

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        n = s.noise(o, 7, 5, 0.6)
        r = s.island()
        col = s.mix(r, s.hsv(c, 0.49, 1.0, 0.7), s.hsv(c, 0.507, 0.95, 1.25))
        col = s.mix(s.ramp(n, [(0.5, 0.0), (0.8, 0.6)]), col, srgb('#6E5743'))
        return s.bsdf(col, 0.82, s.bump(n, 0.25, 0.01), 0.25)

    return material('clay', b)


def m_metal(name, c, rough=0.3):
    """bare metal"""

    def b(s):
        n = s.noise(s.obj(), 12, 4)
        return s.bsdf(srgb(c), s.math('ADD', rough, s.math('MULTIPLY', n, 0.2)), None, 0.5, 1.0)

    return material(name, b)


def m_stone():
    """stone, a shade per block"""

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        r = s.island()
        n = s.noise(o, 11, 6, 0.65)
        n2 = s.noise(o, 2.5, 3)
        col = s.mix(r, s.hsv(c, 0.49, 0.9, 0.72), s.hsv(c, 0.51, 1.0, 1.2))
        col = s.mix(s.ramp(n, [(0.45, 0.0), (0.75, 0.5)]), col, srgb('#6B5C4B'))
        return s.bsdf(col, 0.9, s.bump(n, 0.6, 0.02), 0.2)

    return material('stone', b)


def m_flat(name, c, rough=0.9, spec=0.1):
    """one plain colour"""
    return material(name, lambda s: s.bsdf(srgb(c), rough, None, spec))


def m_bark():
    """bark with long cracks"""

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        n = s.noise(s.map(o, (1, 1, 0.22)), 7, 6, 0.65)
        v = s.voro(s.map(o, (1, 1, 0.3)), 9)
        n2 = s.noise(o, 1.2, 4)
        col = s.mix(s.ramp(n, [(0.32, 0.0), (0.68, 1.0)]), s.hsv(c, 0.5, 1.05, 0.55), s.hsv(c, 0.5, 0.9, 1.25))
        col = s.mix(s.ramp(n2, [(0.5, 0.0), (0.75, 0.35)]), col, srgb('#8D8A72'))
        h = s.math('ADD', n, s.math('MULTIPLY', v, 0.4))
        return s.bsdf(col, 0.95, s.bump(h, 0.9, 0.05), 0.1)

    return material('bark', b)


def m_paint_v():
    """old painted timber, colour from vertices"""

    def b(s):
        o = s.obj()
        c = s.attr('Col')
        n = s.noise(s.map(o, (3, 3, 1)), 9, 6, 0.7)
        n2 = s.noise(o, 3, 4)
        col = s.mix(s.ramp(n2, [(0.3, 0.0), (0.75, 1.0)]), s.hsv(c, 0.5, 1.0, 0.8), s.hsv(c, 0.5, 0.92, 1.2))
        col = s.mix(s.ramp(n, [(0.60, 0.0), (0.66, 0.8)]), col, srgb('#8A6B4C'))
        return s.bsdf(col, 0.6, s.bump(n, 0.25, 0.01), 0.35)

    return material('paint_v', b)

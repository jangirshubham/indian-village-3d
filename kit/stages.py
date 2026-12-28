"""Renders the same view at every stage of the build: plain clay first, then full colour in flat studio light.

  python kit/stages.py <project> [--samples 12] [--colour-samples 30] [--scale S] [--only 0,1,colour,bare]

Each file also carries cryptomattes: exact masks of every object, which prep.py turns into cut-outs.
"""

import argparse
import json
import math
import os
import re
import time

import bpy

from project import blend_file, build_steps, open_project, stage_of, work
from render import add_camera, add_sun, clear, new_world, quality, save_as

CLAY = dict(main='#E9E0D2', ground='#D6CBB9', track='#EBE1D1', dark='#7B7065', dark_things=None)
STUDIO = dict(az=-127, el=40, strength=3.0, colour=(1, 0.965, 0.92), angle=9, sky=(0.90, 0.95, 1.0), sky_strength=0.52)


def clay(name, colour, track=None):
    """matt clay; the ground can show a lighter track, read from the mesh attribute 'mask' (x = track)"""
    from toolkit import NB, srgb

    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    m.node_tree.nodes.clear()
    b = NB(m.node_tree)
    c = srgb(colour)
    if track:
        x = b.sep(b.attr('mask', 'Vector'))
        edge = b.math('SUBTRACT', b.noise(b.pos(), 26, 3, 0.6), 0.5)
        f = b.ramp(b.math('ADD', x[0], b.math('MULTIPLY', edge, 0.35)), [(0.35, 0.0), (0.60, 1.0)])
        c = b.mix(f, c, srgb(track))
    d = b.n('ShaderNodeBsdfDiffuse')
    b.set(d.inputs[0], c)
    b.out(d.outputs[0])
    return m


def main():
    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('--samples', type=int, default=12)
    a.add_argument('--colour-samples', type=int, default=30)
    a.add_argument('--scale', type=float)
    a.add_argument('--only')
    a = a.parse_args()
    plan = open_project(a.project, a.scale)
    C, S = {**CLAY, **plan.CLAY}, {**STUDIO, **plan.STUDIO}
    bpy.ops.wm.open_mainfile(filepath=blend_file(plan))
    scene = bpy.context.scene
    clear(scene, lamps=True)  # the scene's own lamps are switched on with the final light
    stage = {o.name: stage_of(plan, o.name) for o in scene.objects}
    json.dump({o.name: [list(r) for r in o.matrix_world] for o in scene.objects}, open(work(plan, 'objects.json'), 'w'))
    add_sun(scene, S['az'], S['el'], S['strength'], S['colour'], S['angle'])
    from toolkit import NB

    b = NB(new_world(scene).node_tree)
    bg = b.n('ShaderNodeBackground')
    bg.inputs[0].default_value, bg.inputs[1].default_value = (*S['sky'], 1), S['sky_strength']
    b.t.links.new(bg.outputs[0], b.n('ShaderNodeOutputWorld').inputs[0])
    add_camera(scene, plan)
    vl = scene.view_layers[0]
    vl.use_pass_cryptomatte_object, vl.pass_cryptomatte_depth = True, 6
    scene.render.use_persistent_data = True  # keeps the geometry between renders

    main_c, dark_c = clay('clay', C['main']), clay('clay dark', C['dark'])
    ground0, ground1 = clay('clay ground', C['ground']), clay('clay track', C['ground'], C['track'])
    own = {me.name: list(me.materials) for me in bpy.data.meshes}
    land = next((s for _, _, s in build_steps(plan) if s['kind'] == 'land'), None)
    grounds = {o.data.name for o in scene.objects if land and o.type == 'MESH' and re.match(land['ground'], o.name)}
    pat = C['dark_things']
    darks = {o.data.name for o in scene.objects if pat and o.type == 'MESH' and re.match(pat, o.name)}

    def dress(in_clay, first):
        for me in bpy.data.meshes:
            for i in range(len(me.materials)):
                if not in_clay:
                    me.materials[i] = own[me.name][i]
                elif me.name in grounds:
                    me.materials[i] = ground0 if first or 'mask' not in me.attributes else ground1
                else:
                    me.materials[i] = dark_c if me.name in darks else main_c

    def run(name, visible, in_clay, first=False, border=None):
        for n, q in stage.items():
            bpy.data.objects[n].hide_render = not visible(q)
        dress(in_clay, first)
        quality(scene, plan, a.samples if in_clay else a.colour_samples, 0, 3 if in_clay else 6, 2 if in_clay else 3, adaptive=False)
        p = work(plan, 'stages', name + '.exr')
        save_as(scene, p.replace('.exr', '_part.exr'), border, '32')  # 32 bit: object ids are stored as floats
        scene.render.image_settings.exr_codec = 'ZIPS'
        t = time.time()
        bpy.ops.render.render(write_still=True)
        os.replace(p.replace('.exr', '_part.exr'), p)
        print('stage %s: %.0f s' % (name, time.time() - t), flush=True)

    last = max(n for n, _, _ in build_steps(plan))
    col = next((s for s in plan.STEPS if s['kind'] == 'colour'), None)
    todo = (
        a.only.split(',')
        if a.only
        else [str(k) for k in range(last + 1)] + (['colour'] if col else []) + (['bare'] if col and col.get('before') else [])
    )
    for q in todo:
        if q == 'colour':
            run('colour', lambda s: s != 'late', False)
        elif q == 'bare':  # the same view before anything was drawn on walls and floors (always render this last)
            for name in col.get('painted_materials', []):
                nt = bpy.data.materials[name].node_tree
                for nd in nt.nodes:
                    if nd.type == 'TEX_IMAGE':
                        for l in [l for l in nt.links if l.from_node == nd]:
                            to = l.to_socket
                            nt.links.remove(l)
                            to.default_value = 0.0 if to.type == 'VALUE' else (0, 0, 0, 1)
            run('bare', lambda s: s not in ('late', 'colour'), False, border=col['before'])
        else:
            run(q, lambda s, k=int(q): isinstance(s, int) and s <= k, True, q == '0')


if __name__ == '__main__':
    main()

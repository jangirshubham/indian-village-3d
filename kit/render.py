"""The final render: camera, low sun, sky light, and the passes that grading needs.

  python kit/render.py <project> [--samples N] [--scale S]
  python kit/render.py <project> --patch 0.60,0.73,0.30,0.41      render only this part again and put it in place

The part is x0,x1,y0,y1 as fractions of the picture, y counted from the bottom. Leave a margin around the thing
you changed, because the outer few pixels are blended. A patch takes seconds where the whole picture takes minutes.

The sky itself is left transparent: grade.py paints it, which gives far more control than a rendered sky.
"""

import argparse
import math
import os
import time

import bpy
import cv2
import numpy as np
from mathutils import Vector

from grade import read
from project import blend_file, final_render, open_project, work


def aim(az, el):
    """unit vector towards the sun; az is measured clockwise from +y, both in degrees"""
    a, e = math.radians(az), math.radians(el)
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


def clear(scene, lamps=False):
    """take out cameras, and the scene's own lamps too if asked"""
    for o in list(scene.objects):
        if o.type == 'CAMERA' or (lamps and o.type == 'LIGHT'):
            bpy.data.objects.remove(o)


def add_sun(scene, az, el, strength, colour, angle):
    d = bpy.data.lights.new('sun', 'SUN')
    d.energy, d.color, d.angle = strength, colour, math.radians(angle)
    o = bpy.data.objects.new('sun', d)
    scene.collection.objects.link(o)
    o.rotation_euler = aim(az, el).to_track_quat('Z', 'Y').to_euler()


def add_camera(scene, plan):
    c = bpy.data.cameras.new('camera')
    c.lens, c.clip_end = plan.CAMERA['lens'], 3000
    o = bpy.data.objects.new('camera', c)
    scene.collection.objects.link(o)
    o.location = plan.CAMERA['pos']
    o.rotation_euler = (Vector(plan.CAMERA['look']) - o.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = o


def new_world(scene):
    w = bpy.data.worlds.new('world')
    scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    w.node_tree.nodes.clear()
    w.mist_settings.start, w.mist_settings.depth, w.mist_settings.falloff = 12, 1400, 'LINEAR'
    return w


def sky_world(scene, az, el, strength):
    """a physical sky for the soft light, with a warm glow from below the horizon instead of black"""
    from toolkit import NB

    b = NB(new_world(scene).node_tree)
    sky = b.n('ShaderNodeTexSky', sky_type='MULTIPLE_SCATTERING')
    sky.sun_disc, sky.sun_elevation, sky.sun_rotation = False, math.radians(el), math.radians(az)
    up = b.sep(b.n('ShaderNodeTexCoord').outputs['Generated'])
    below = b.math('LESS_THAN', up[2], 0.0)
    light = b.n('ShaderNodeBackground')
    light.inputs[1].default_value = strength
    b.t.links.new(sky.outputs[0], light.inputs[0])
    earth = b.n('ShaderNodeBackground')
    earth.inputs[0].default_value, earth.inputs[1].default_value = (0.42, 0.30, 0.18, 1), 0.5
    out = b.n('ShaderNodeOutputWorld')
    b.t.links.new(b.mixsh(below, light.outputs[0], earth.outputs[0]), out.inputs[0])


def quality(scene, plan, samples, seed=0, bounces=6, diffuse=3, adaptive=True):
    s = scene.render
    s.engine = 'CYCLES'
    s.resolution_x, s.resolution_y, s.film_transparent = plan.W, plan.H, True
    c = scene.cycles
    c.device, c.samples, c.seed = 'CPU', samples, seed
    c.use_adaptive_sampling, c.adaptive_threshold = adaptive, 0.015
    c.use_denoising, c.denoiser = True, 'OPENIMAGEDENOISE'
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = bounces, diffuse, 2, 4
    c.transparent_max_bounces, c.sample_clamp_indirect = 10, 6
    c.caustics_reflective = c.caustics_refractive = False
    scene.view_layers[0].use_pass_mist = True


def save_as(scene, path, border=None, bits='16'):
    im = scene.render.image_settings
    im.media_type, im.file_format, im.color_depth = 'MULTI_LAYER_IMAGE', 'OPEN_EXR_MULTILAYER', bits
    r = scene.render
    r.use_border = r.use_crop_to_border = bool(border)
    if border:
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = border
    r.filepath = path


def put_patch(plan, crop, border):
    """blend a re-rendered part into the finished render -> work/final.npy"""
    whole, part = (np.concatenate([q[0], q[1][..., None], q[2][..., None]], -1) for q in (read(final_render(plan)), read(crop)))
    (H, W), (h, w) = whole.shape[:2], part.shape[:2]
    X, Y, best = int(round(border[0] * W)), int(round((1 - border[3]) * H)), None
    for y in range(max(Y - 2, 0), min(Y + 2, H - h) + 1):  # rounding can shift the part by a pixel
        for x in range(max(X - 2, 0), min(X + 2, W - w) + 1):
            e = float(np.median(np.abs(whole[y : y + h, x : x + w, :3] - part[..., :3])))
            best = min(best, (e, x, y)) if best else (e, x, y)
    _, x, y = best
    e = max(3, int(round(14 * plan.PX)))
    m = np.zeros((h, w), np.float32)
    m[0 if y == 0 else e : h if y + h == H else h - e, 0 if x == 0 else e : w if x + w == W else w - e] = 1
    m = cv2.GaussianBlur(m, (0, 0), e / 3)[..., None]
    whole[y : y + h, x : x + w] = whole[y : y + h, x : x + w] * (1 - m) + part * m
    np.save(work(plan, 'final.npy'), whole)
    print('patched', w, 'x', h, 'pixels at', x, y, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('project')
    a.add_argument('--samples', type=int)
    a.add_argument('--scale', type=float)
    a.add_argument('--seed', type=int, default=3)
    a.add_argument('--patch', help='x0,x1,y0,y1 as fractions, y from the bottom')
    a = a.parse_args()
    plan = open_project(a.project, a.scale)
    bpy.ops.wm.open_mainfile(filepath=blend_file(plan))
    scene = bpy.context.scene
    clear(scene)
    s = plan.SUN
    if s['strength'] > 0:
        add_sun(scene, s['az'], s['el'], s['strength'], s['colour'], s['angle'])
    sky_world(scene, s['az'], s['el'], s['sky'])
    add_camera(scene, plan)
    quality(scene, plan, a.samples or plan.SAMPLES, a.seed)
    border = [float(q) for q in a.patch.split(',')] if a.patch else None
    out = work(plan, 'patch.exr' if border else 'final.exr')
    save_as(scene, out.replace('.exr', '_part.exr'), border)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    os.replace(out.replace('.exr', '_part.exr'), out)
    print('rendered in %.0f s' % (time.time() - t), flush=True)
    if border:
        put_patch(plan, out, border)

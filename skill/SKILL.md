---
name: code-3d-scenes
description: Makes detailed 3D pictures of places and scenes purely from Python code (Blender Cycles, no image generator), and a "how it was built" video in which the scene assembles itself step by step with captions and music. Use it when the user asks for an image, illustration, wallpaper or cover picture of a place or scene (a village, street, house, landscape, shop, festival), for a realistic or 3D-looking picture made with code, or for a build-up, progression, timelapse or making-of video of such a picture, also for YouTube, even if they never mention 3D or Blender. Not for charts, diagrams, logos, icons, UI mockups, CAD or 3D printing.
---

# 3D scenes from code

A project is a folder with `scene.py` (models the objects) and `plan.py` (camera, light, sky, film steps). The kit renders and grades the picture and can compose a build film from it. Run every command from this skill's folder copied to a writable place.

A detailed scene takes an hour or more, most of it rendering. Say so at the start and send a draft as soon as one looks good, so the user can redirect early.

## Set up

```
cp -r <this skill's folder> ~/scenes && cd ~/scenes
uv venv --python 3.13 .venv && uv pip install -p .venv -r requirements.txt     # or python3.13 -m venv + pip
.venv/bin/python kit/run.py draft examples/lighthouse --scale 0.25             # proves that everything works
```

It needs about 1.5 GB and ffmpeg. bpy 5.1 and later exist only for Python 3.13.

## Work

1. Decide in a few lines: the star of the picture, what is near, in the middle and far, time of day, where the light comes from, what people are doing. Ask where a film will be shown, since that fixes its shape.
2. Copy `examples/lighthouse` to a new folder and write the camera, SUN and LOOK in plan.py. Read `references/look.md`.
3. Model in scene.py: ground, buildings, things, plants. Look at `media/parts.jpg` for ready-made parts and read `references/modelling.md` for making new ones.
4. Draft and look at the image yourself, whole and in enlarged crops:
   `.venv/bin/python kit/run.py build <project>` then `... picture <project> --scale 0.4 --samples 8`.
   Fix the most obvious fault first. Expect four to eight rounds.
5. Final picture: `... picture <project>`. Time grows with pixels times samples, so estimate it from the draft. Run anything over a few minutes in the background and wait for it. Repair single spots with `--patch` (look.md).
6. Film, if wanted: read `references/film.md`, write STEPS, try `... draft <project>`, look at stills of every step, then `... stages <project>` and `... film <project>`.
7. Deliver from `<project>/out/`. Say that a film shows stages rendered afterwards, not a recording of the work.

## What makes it look real

- Low light from the side, warm sun against cooler shade, distance fading into the sky.
- Fine detail near the camera (grass, stones, straw), simple shapes far away.
- Nothing perfect: vary the size, turn and shade of every copy, round every edge, sink things slightly into the ground.
- Signs of life: someone doing something, washing on a line, smoke, a path worn by feet.

## Faults met before

| Seen | Cause and cure |
|---|---|
| A stray object at the origin | a `clone()` that was never placed |
| Things float | set exactly at ground height; sink them 2 to 5 cm and check the shadow |
| Pink or orange clouds by day | tinted near-white; use neutral white |
| Pale fringes on leaves | mist brighter than the sky; leave the mist colours out |
| Patch does not fit | a shared random generator shifted later objects; give additions their own |
| Render stops for memory | too many unique meshes; use `scatter()` and `clone()` |
| "plan.py does not say when X appears" | the object is in no step; add its name to a pattern |

Do not model known characters, brands or real people's likenesses.

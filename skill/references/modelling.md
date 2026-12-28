# Modelling: building scene.py

Contents: [conventions](#conventions) · [skeleton](#skeleton-of-a-scene) · [ground](#ground) · [hard things: MB](#hard-things-mb) · [soft things: SDF](#soft-things-sdf) · [materials](#materials) · [plants and crowds: scatter](#many-copies-scatter) · [ready-made parts](#ready-made-parts) · [names](#names-decide-what-the-film-can-do)

`media/parts.jpg` shows every ready-made part with its name. Look at it before modelling something that may already exist.

## Conventions

- Metres. z is up, the camera usually looks towards +y, so y is distance and x goes left to right.
- Houses, people and animals are made facing -y (towards the camera), standing on z = 0 at the origin. `place()` moves them.
- Angles in `place()` are radians, counted anticlockwise seen from above.
- Colours: `srgb('#C2185B')`. Blender wants linear light, so never pass a hex colour's raw numbers.
- Every random choice comes from a seeded generator (`np.random.default_rng(21)`). The same code must give the same scene, or a patch render will not fit. Give a thing you add later its own generator so that everything after it stays where it was.

## Skeleton of a scene

```python
import os
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)      # before the kit's modules create anything
from toolkit import *                                  # also brings np, math, bpy
from materials import *
from homes import *; from trees import *; from figures import *; from props import *

def height(x, y): ...                                  # arrays in, array out
def z(x, y): return float(height(np.array([x], np.float32), np.array([y], np.float32))[0])

terrain('ground', height, ground_mat(), mask)
place(mud_hut(), (-6, 4, z(-6, 4)), rz=0.2)
...
bpy.ops.wm.save_as_mainfile(filepath=os.environ['KIT_WORK'] + '/scene.blend')
```

`examples/lighthouse/scene.py` is a complete scene in about 200 lines. `village/scene.py` is the big one.

## Ground

`terrain(name, height, mat, mask, x=(start, fine from, fine to, end), y=(...), step)` makes a grid that is fine near the camera and coarse far away. Real ground is never flat: add two or three sizes of `fbm` (a slow swell of 0.3 to 0.5 m, bumps of 0.1 m, grain of 0.01 m), and press paths and ruts into it. `mask(x, y)` returns up to three values per point (path, bare earth, field ...) for the ground material; the first also shows as the light track in the clay stages.

Dig things in: anything standing exactly at ground height looks as if it floats. Sink walls, posts and rocks a few centimetres.

## Hard things: MB

`MB()` collects pieces and turns them into one mesh with a colour per point.

```python
M = MB()
M.box((0, 0, 0.45), (1.2, 0.6, 0.06), col=srgb('#8A6A48'), bev=0.01)       # centre, size; bev rounds the edges
M.beam((0, 0, 0), (0.1, 0, 0.45), 0.06, col=(0.3, 0.2, 0.1))               # box between two points
M.tube([(0, 0, 0), (0.1, 0, 1), (0.3, 0, 1.8)], [0.05, 0.04, 0.02], 9, srgb('#7A5A3A'))   # bent bar, radius per point
M.lathe([(0.001, 0), (0.2, 0.05), (0.25, 0.3), (0.1, 0.5)], 32, col=srgb('#B5613A'))      # turned shape: (radius, z)
M.sheet(P, srgb('#D5307A'))                                                # surface through an (a, b, 3) grid: cloth, sails
table = M.obj('table', m_vcol())
```

Always give boxes a small `bev`: a real edge catches a line of light, a perfect edge looks like a computer. Put many small pieces into one MB (all tiles of a roof, all stones of a well), not one object each.

## Soft things: SDF

For anything that grew or was shaped by hand: people, animals, mud walls, rocks, bread. Shapes melt into each other.

```python
s = SDF()
s.ell((0, 0, 1.4), (0.09, 0.10, 0.12), srgb('#8A5A3C'), 0)                 # head: centre, radii, colour, blend
s.cap((0, 0, 0.8), (0, 0, 1.25), 0.16, 0.12, srgb('#C2185B'), 0.05)        # body: from, to, radius at each end
s.chain([(0.14, 0, 1.2), (0.25, 0, 1.0), (0.2, -0.1, 0.8)], [0.04, 0.035, 0.03], srgb('#8A5A3C'), 0.02)   # arm
s.box((0, 0, 0.4), (0.5, 0.3, 0.1), 0.02, srgb('#DDDDDD'), 0.02, op='s')   # op='s' cuts away: doors, windows, bowls
body = s.obj('person', res=0.012, mat=fig_mat(), disp=lambda p: (fbm(p * 12, 2, 1) - 0.5) * 0.01)
```

`res` is the voxel size: 0.010 to 0.014 for people near the camera, 0.03 to 0.05 for walls and rocks. Halving it takes eight times as long. `disp` adds bumps, `paint(points, colours)` recolours afterwards (borders, patterns, dust near the ground).

People read as people through posture, not detail: a bent arm, weight on one leg, a turned head, something in the hands. Draw faces with a nose, eyes and hairline only; at picture size more turns uncanny.

## Materials

| call | for |
|---|---|
| `m_vcol(name, rough, spec, var, bump, scale)` | anything coloured through MB or SDF; `var` = patchiness |
| `m_plaster(name, wall, band, band height, trim, stain)` | painted walls with rain streaks |
| `m_mud()`, `m_wood(name, c1, c2)`, `m_paint(name, colour)`, `m_paint_v()` | mud, bare wood, old paint |
| `m_clay()`, `m_stone()`, `m_metal(name, colour)`, `m_bark()` | tiles, stone, metal, bark |
| `m_cloth()`, `m_leaf()`, `m_straw()` | thin things that light shines through |
| `m_art(png, W, H, x0, z0)` | a white drawing painted on a mud wall; make the PNG with cairo, white on black (see `village/wall_art.py`) |

A new material is a function that receives an `NB` (node builder) and returns a shader:

```python
def m_brick():
    def b(s):
        p = s.obj()
        n = s.noise(p, 9, 5, 0.6)
        col = s.mix(s.island(), srgb('#9C4A32'), srgb('#C06A48'))            # a shade per brick
        col = s.mix(s.ramp(n, [(0.5, 0), (0.75, 0.6)]), col, srgb('#6B4A3A'))  # dirt
        return s.bsdf(col, 0.85, s.bump(n, 0.4, 0.01), 0.2)                    # colour, roughness, relief, shine
    return material('brick', b)
```

Two or three shades mixed by noise, a little dirt, a little relief: that is what separates a wall from a coloured box. Materials are kept by name, so two different looks need two names.

## Many copies: scatter

`scatter(name, points, rotations, scales, [objects])` puts tens of thousands of copies on points for almost no memory: grass (`tuft`), `flower`, `mustard`, crops, bushes, stones, far trees. Make 3 to 8 different source objects, vary scale and turn, and thin them out with a density function so that paths, floors and doorways stay clear (see `scatter_on` in the lighthouse example). Grass where the camera stands is what makes a foreground rich: 40,000 to 100,000 tufts are fine.

`clone(objects)` copies a house or tree that is used two or three times. Place every clone, or it stays at the origin.

## Ready-made parts

All return a list of objects unless noted. Sizes in metres.

| part | call |
|---|---|
| Houses (`homes`) | `mud_hut(art=None)` · `tiled_house()` · `painted_house(col)` · `temple()` |
| for own houses | `thatch(name, W, D, z0, rise)` · `tile_slope(mb, ridge0, ridge1, eave0, eave1)` · `door_leaf(mb, w, h, col, x0, y, z0)` · `garland(name, a, b, sag, n)` · `cloth_panel(mb, a, b, h, col, border)` |
| Pots (`homes`) | `pot(kind)` returns an MB; kind `matka`, `kalash`, `bowl`, `bucket` |
| Trees (`trees`) | `banyan()` · `neem(name, seed, H, cols=...)` (any round tree) · `palm(name, h, seed, lean, 'coco' or 'date')` · `banana(name, seed, h)` · `tree(name, crowns, fork, ...)` for others · `chabutra()` platform |
| Plants (single object, for `scatter` or `place`) | `tuft(name, n, h, spread, cols)` · `flower(name, col, n)` · `mustard(name)` · `bush(name, radii, n, leaf, cols, flowers, fcol)` |
| People (`figures`) | `woman(name, sari, border, blouse, pose)` pose `pot`, `hip`, `well` · `man(name, pose, kurta, dhoti, turb)` pose `stand`, `sit`, `cross` · `kid(name, shirt, shorts, pose)` pose `run`, `kite`; `skin=SK1`, `SK2`, `SK3` |
| Animals (`figures`) | `cow(name, body, shade)` · `goat(name)` · `hen(name, rooster=, peck=)` · `peacock()` |
| Things (`props`) | `well()` · `cart()` · `charpai()` · `haystack()` · `handpump()` · `bicycle()` · `fence(points)` · `pole()` · `wire(a, b)` (single object) · `kite(name, c1, c2)` · `tulsi()` · `hoop()` |
| Signs and lights (`toolkit`) | `text(name, words, size)` (single object, Latin letters) · `lamp(name, at, watts, colour, size)` |

The parts come from an Indian village. For anything else, take the nearest one as a pattern: `man` for other clothes, `painted_house` for a shop, `cart` for a car. Write new parts as functions in the project's own `parts.py`.

## Names decide what the film can do

The film finds things by object name with regular expressions, so name everything on purpose: `boat_hull`, `boat_sail`, `lamp_post`. All pieces of one thing share a prefix. Copies made by Blender get `.001`, `.002`. Do not let two things that should appear at different moments share a prefix.

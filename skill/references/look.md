# Look: camera, light, sky (plan.py)

Contents: [picture settings](#picture-settings) · [camera](#camera) · [light](#light) · [LOOK](#look) · [tested recipes](#tested-recipes) · [your own sky](#painting-something-extra-into-the-sky) · [patches](#fixing-one-spot-without-rendering-everything)

The render contains no sky. `render.py` makes the objects, their transparency and their distance; `grade.py` paints sky, clouds, mist, smoke, birds and tone in about ten seconds. So change the look as often as you like without rendering again:

```
python kit/grade.py <project> --scale 0.4
```

A change to CAMERA, SUN or the scene needs a new render.

## Picture settings

```python
NAME = 'Chai Stall'        # file name of the results
SIZE = (2400, 1800)        # pixels; positions in plan.py are in these pixels, at any --scale
SAMPLES = 48               # light samples per pixel; 8-10 for drafts, 40-60 for the final picture
```

## Camera

`CAMERA = dict(pos=(x, y, z), look=(x, y, z), lens=34)`. `lens` is in mm on a 36 mm wide sensor: 24 to 28 wide and roomy, 35 natural, 50 to 85 flat and close.

- Slightly raised (4 to 7 m up, looking a little down) shows how a place is laid out. Eye height (1.6 m) puts the viewer inside it.
- Something near, something in the middle, something far. A path, river or street that leads into the picture ties them together.
- One thing is the star. It stands about a third in from a side, not in the centre and not cut by the edge.
- Check that nothing important hides behind something else, and that tops of towers and trees have air above them.

Half of the picture's width at distance d is `d * 18 / lens`, half of its height is that times height / width. Use it to know whether a thing is in view before rendering.

## Light

`SUN = dict(az, el, strength, colour, sky, angle)`

- `az`: degrees clockwise from +y (the usual viewing direction). -127 is behind the camera to the left, 90 is right, 0 is straight ahead (backlight).
- `el`: height above the horizon. 8 to 20 gives long shadows and warm, sculpted light; above 45 everything flattens.
- `strength`: 4 to 6 for sunlight, 0.3 for moonlight, 0 for none. `sky`: soft light from the sky, 0.1 to 0.2 by day, 0.004 at night. The ratio between them is the contrast.
- `angle`: size of the sun; 1 gives crisp shadows, 40 to 60 an overcast sky.

Side light from behind the camera is the safest choice. Lamps and lit windows: `lamp(name, at, watts, colour, size)` in scene.py; 40 to 70 W for a window or porch, 500 W for a beacon at dusk or night. They stay off in the clay stages of the film and come on with the final light.

## LOOK

Everything has a default (a clear neutral day), so write only what differs. Dictionaries are merged key by key.

| key | meaning |
|---|---|
| `sky` | list of (degrees above the horizon, colour), from below 0 upwards |
| `glow` | brighter sky around the sun: `az`, `width`, `height` in degrees, `colour`, `amount` 0..1 |
| `clouds` | list of (degrees to the right of +y, degrees up, width, height). 3 to 8 clouds, different sizes, smaller and flatter near the horizon |
| `cloud_colours` | shaded, middle, lit |
| `wisps` | high thin streaks: `amount` 0..1, `colour` |
| `mist` | `density` (0.0005 clear, 0.003 hazy morning, 0.006 fog), `near` = metres that stay clear, `sun_side` / `far_side` colours; leave the colours out and distance fades into the horizon colour, which is nearly always right |
| `smoke` | list of dict(x, y, height, amount), x and y from 0 to 1 across the picture |
| `birds` | list of (x, y, size, wing lift, tilt), x and y from 0 to 1 |
| `exposure`, `saturation`, `contrast`, `vignette` | 1.0 to 1.4, 0.9 to 1.1, 0 to 0.2, 0 to 0.25 |

Colours are written the way they should look on screen; the code works out the light value behind the tone curve. One trap: a near-white with a tint (`#FFF3E6`) turns pink or orange when it is blended half transparent over blue. For daylight use neutral whites and keep tints for dawn and dusk, where they belong.

Clouds are drawn as piles of puffs. With a big difference between their three colours they look carved in stone, so keep the three close together, and for a grey day leave `clouds` empty and raise `wisps` instead.

## Tested recipes

Clear day: leave LOOK empty or add clouds. `SUN = dict(az=-140, el=52, strength=4.4, colour=(1, 0.95, 0.88), sky=0.13)`

Golden morning: `SUN` and `LOOK` of `village/plan.py`. Evening over the sea: `examples/lighthouse/plan.py`.

Overcast:

```python
SUN = dict(az=-140, el=60, strength=1.0, colour=(0.92, 0.96, 1.0), sky=0.20, angle=60)
LOOK = dict(
    saturation=0.90,
    sky=[(-4, '#C6CBCF'), (0, '#C9CED2'), (10, '#A9B2BA'), (25, '#828D98'), (40, '#6B7681')],
    wisps=dict(amount=0.75, colour='#C4CBD1'),
    mist=dict(density=0.0035),
)
```

Night, with lamps in scene.py:

```python
SUN = dict(az=-60, el=38, strength=0.35, colour=(0.62, 0.74, 1.0), sky=0.004)      # the moon
LOOK = dict(
    exposure=1.35, vignette=0.25,
    sky=[(-4, '#1B2A4A'), (0, '#22345A'), (8, '#16264A'), (20, '#0C1734'), (40, '#070E24')],
    glow=dict(az=-30, width=40, height=12, colour='#3A4E80', amount=0.35),
    cloud_colours=('#14203E', '#24345C', '#41548A'), wisps=dict(amount=0.10, colour='#5A6EA8'),
    mist=dict(density=0.0009, near=20),
)
```

## Painting something extra into the sky

If plan.py has a function `paint_sky(sky, look)`, it may change the sky before the clouds go over it: stars, a moon, a rainbow, fireworks. `sky` is a (H, W, 3) array of light values, `look.elev` and `look.azim` give every pixel's direction in degrees, `look.screen('#C8D4FF')` turns a screen colour into light.

```python
import numpy as np

def paint_sky(sky, look):
    g = np.random.default_rng(3)
    H, W = look.elev.shape
    for _ in range(420):                                             # stars
        x, y = int(g.integers(2, W - 2)), int(g.integers(2, H - 2))
        if look.elev[y, x] > 2:
            sky[y : y + 1 + int(g.random() < 0.15), x] += look.screen('#C8D4FF') * g.uniform(0.15, 1.0) ** 2
    return sky
```

## Fixing one spot without rendering everything

After the final render, look at it in crops at full size. If one thing is wrong (a hat, a pot, a pattern), fix it in scene.py, build, and render only that spot:

```
python kit/run.py build <project>
python kit/render.py <project> --patch 0.60,0.73,0.30,0.41      # x0,x1,y0,y1 as fractions, y from the bottom
python kit/grade.py <project>
```

Leave a margin of 2 % around the thing and its shadow. This fits only if the rest of the scene came out the same as before, hence the advice to give late additions their own random generator. If the film stages are already rendered, render the stages that show the thing again too: `python kit/stages.py <project> --only 4,5,6,colour`.

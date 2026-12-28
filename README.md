# Indian village, made with code

![An Indian village at dawn](media/indian-village.jpg)

Everything here comes from Python: the houses, a banyan with 39,300 leaves, 13 villagers, the animals, the light and the sky. There is no image generator, no downloaded 3D model and no photo in it. Blender, used as a Python library, works out the light.

[![The scene being built](media/how-it-was-made.gif)](https://youtu.be/ksC3Zqifumg)

**[Watch the full film with music on YouTube](https://youtu.be/ksC3Zqifumg)** (53 seconds), or open the [square version](media/how-it-was-made.mp4) in this repository. It shows the scene coming together in nine steps. It is not a screen recording: each stage was rendered separately, in a tidier order than the real work.

## Run it

You need Python 3.13, ffmpeg and a few GB of free disk. A graphics card is not needed.

```
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python kit/run.py draft village        # small and rough: about 7 minutes on 2 CPU cores
python kit/run.py all village          # full size: about an hour
python kit/film.py village encode --wide   # the film again as 1920 x 1080, for YouTube
```

Finished files go to `village/out/`, drafts to `village/work-0.4/`.

## What is where

| | |
|---|---|
| `village/scene.py` | models the village |
| `village/plan.py` | camera, light, sky and the steps of the film |
| `village/wall_art.py` | the wall painting and the rangoli |
| `kit/toolkit.py`, `materials.py`, `parts/` | modelling tools, surfaces, and ready-made houses, trees, people, animals and things |
| `kit/render.py`, `grade.py` | the 3D render, then the painted sky, mist and colour |
| `kit/stages.py`, `prep.py`, `film.py`, `music.py` | the build film and its synthesised soundtrack |
| `examples/lighthouse` | a much smaller scene made with the same kit: the best place to start your own |
| `examples/parts` | one picture of every ready-made part |
| `skill/` | guides to the kit; `python skill/pack.py` packs it all as a Claude skill |

![The lighthouse example](media/lighthouse.jpg)

## Licence

The code is under the [GNU General Public License v3.0](LICENSE): use and change it freely, and if you share your version, share it under the same licence. This also fits [what Blender asks](https://www.blender.org/about/license/) of published scripts that use its Python API. The fonts in `kit/fonts` are under the SIL Open Font License.

Written with Claude.

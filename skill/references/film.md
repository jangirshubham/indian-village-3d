# The build film (STEPS, MOVES and music in plan.py)

The film is composed in 2D from still renders, so it needs no animation in Blender. `stages.py` renders the same view after every step in grey clay, once in colour under flat light, and `render.py` has made the finished picture. `prep.py` cuts every object out of those renders by its name; `film.py` lets the cut-outs jump into place, on the beat of the music that `music.py` writes from the same plan.

## Steps

`step(kind, seconds, title, text, ...)`, in this order; `examples/lighthouse/plan.py` is a short complete list.

| kind | shows | extra |
|---|---|---|
| `opening` | finished picture, quick rewind | `hold=` |
| `land` | the ground rolls out | `ground=` pattern, `horizon=` pattern for hills |
| `pop` (one or more) | things jump up one by one | `things=[...]`, `also=` pattern that only fades in |
| `spread` (optional) | grass grows from near to far | `objects=` pattern |
| `colour` | paint runs over everything | `origin=(x, y)` pixel where it starts, `hold`, `speed`, `begin`, `loose=` pattern of ground and grass |
| `light` | final light | `flash=False` for night |
| `sky` (optional) | sky, mist, birds, smoke | |
| `end` | finished picture, still alive | |

`thing(name, pattern, at, seconds, depth, note=, sound=)`: `pattern` is a regular expression for object names, `at` is seconds into the step, `depth` the y distance (it decides what covers what). `split=True, spread=0.6` makes separate copies pop one after another. `grow='y'` only stretches upwards.

Every object must belong to a step; otherwise the program stops and names it. Things that appear only at the end go into `LATE = r'^kite'`.

Sounds: `none`, `wood`, `clay`, `mallet`, `light mallet`, `cowbell`, `temple bell`, `bicycle bell`, `ripple`, `patter`, `whoosh`, `chord`; without one, a plucked string. `note` counts up a five-note scale. `SOUND = dict(drum=False, drone=False, flute=False)` removes the Indian accompaniment.

`MOVES` is a list of (step counted from 0, seconds into it, centre x, centre y, width) in full-size pixels; start and end on the full picture. `FLOATERS` lists things in the open sky that should drift (see the village).

## Shape: ask where the film will be shown

- YouTube: 1920 x 1080. With a 4:3 picture use `python kit/film.py <project> encode --wide --crf 18`, which puts the captions beside it. Short square or upright films may be treated as Shorts there.
- Square: a 4:3 picture with `VIDEO = dict(width=1440, panel=360)` (default).
- Upright, 1080 x 1920: `SIZE` in the ratio 1080:1560 with `VIDEO = dict(width=1080, panel=360)`.
- `panel=0` leaves the captions out.

## Check before the full encode

`python kit/film.py <project> stills 0.5 6 14 25 33` draws single moments; add `--wide` for that layout. Look at one moment inside every step. Prep prints things that are not visible and steps that are too short. A caption that is too long is reported too.

You cannot hear the music. Say so, and check only its level: `ffmpeg -i film.mp4 -af volumedetect -f null - 2>&1 | tail -8`.

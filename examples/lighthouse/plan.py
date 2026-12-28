"""Camera, light and build steps of the lighthouse example."""

from project import step, thing

NAME = 'Lighthouse'
SIZE = (1920, 1080)
CAMERA = dict(pos=(-1.5, -15, 5.4), look=(0.2, 14, 6.9), lens=28)
SUN = dict(az=112, el=11, strength=5.6, colour=(1, 0.62, 0.32), sky=0.12)  # low, from the right
SAMPLES = 48
LOOK = dict(
    sky=[(-4, '#F6C9A0'), (0, '#F9CDA0'), (4, '#F3B8A0'), (9, '#C9A9B8'), (15, '#8E9FC4'), (24, '#5B7FB4'), (40, '#3F67A4')],
    glow=dict(az=24, width=30, height=9, colour='#FFD7A0', amount=0.65),
    clouds=[(-20, 12, 15, 3.4), (-4, 18, 12, 2.8), (17, 13, 14, 2.6), (26, 7, 12, 1.4), (-28, 6, 10, 1.3), (6, 7.5, 9, 1.2)],
    cloud_colours=('#A98BA8', '#F0B7A2', '#FFE3C4'),
    mist=dict(density=0.0009, near=20, sun_side=(0.95, 0.70, 0.55), far_side=(0.80, 0.62, 0.64), az=24, width=36),
    birds=[(0.62, 0.20, 1.1, 0.5, -0.1), (0.655, 0.17, 0.9, 0.8, 0.1), (0.69, 0.22, 0.8, 0.3, 0), (0.30, 0.30, 0.7, 0.6, 0.05)],
)
VIDEO = dict(width=1280, panel=320)
PANEL = dict(back=(24, 52, 74), text=(246, 240, 228), accent=(244, 176, 74), soft=(200, 214, 220), border='line', plaster=False)

STEPS = [
    step('opening', 2.4, 'Lighthouse', 'Built step by step, in code'),
    step('land', 3.6, 'The headland', 'Grassy ground above the sea', ground=r'^(ground|sea)$'),
    step(
        'pop',
        3.6,
        'The buildings',
        'A lighthouse and its keeper\'s cottage',
        things=[thing('tower', r'^tower', 0.3, 1.0, 15.5, note=0), thing('cottage', r'^cottage', 1.2, 0.8, 14, note=3)],
    ),
    step(
        'pop',
        3.6,
        'Small things',
        'Palms, a fence, rocks, a boat and the keeper',
        things=[
            thing('palms', r'^palm', 0.0, 0.9, 18, split=True, spread=0.6, note=3),
            thing('fence', r'^fence', 0.3, 0.6, 5.6, note=5, grow='y', sound='wood'),
            thing('rocks', r'^rock', 0.75, 0.5, 3.0, split=True, spread=0.75, sound='clay'),
            thing('boat', r'^boat', 1.65, 0.6, 47, note=7, sound='wood'),
            thing('keeper', r'^keeper', 2.1, 0.6, 6.6, note=8, sound='mallet'),
        ],
    ),
    step('spread', 3.6, 'Grass', 'It grows from near to far', objects=r'^(grass|flowers)'),
    step(
        'colour',
        4.8,
        'The colour',
        'Everything gets its paint',
        origin=(1050, 420),
        hold=60,
        speed=620,
        begin=0.6,
        loose=r'^(ground|sea|grass|flowers)',
    ),
    step('light', 3.6, 'The sunlight', 'A low evening sun from the right'),
    step('sky', 4.8, 'The sky', 'Clouds, haze and gulls'),
    step('end', 4.8, 'Lighthouse', 'From bare land to finished picture'),
]
# slow camera moves: (step number counted from 0, seconds into it, centre x, centre y, width of the view in pixels)
MOVES = [
    (0, 0, 960, 540, 1920),
    (2, 0, 960, 540, 1920),
    (2, 1.5, 940, 520, 1740),
    (3, 0, 940, 520, 1740),
    (3, 1.2, 960, 560, 1800),
    (4, 0, 960, 560, 1800),
    (4, 1.4, 960, 540, 1920),
    (-1, 0, 960, 540, 1920),
]

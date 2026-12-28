"""A plain studio view of all parts. Without STEPS a project makes only the picture."""

NAME = 'Parts'
SIZE = (2400, 1800)
CAMERA = dict(pos=(0, -21, 24), look=(0, 17.9, 0), lens=35)
SUN = dict(az=-135, el=42, strength=3.6, colour=(1, 0.93, 0.84), sky=0.13, angle=3)
SAMPLES = 32
LOOK = dict(
    exposure=1.0, mist=dict(density=0), sky=[(-90, '#E9DCC6'), (90, '#E9DCC6')], glow=dict(amount=0), wisps=dict(amount=0), vignette=0.04
)

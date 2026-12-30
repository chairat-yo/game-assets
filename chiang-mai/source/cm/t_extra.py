"""extra materials for the monuments"""
import numpy as np
from .tex import *
from .tex import mk, fbm, u01, uv, pick, mix, ramp, flat, C, sstep
@mk('bronze', 1.2, .6)
def bronze():
    """cast bronze: brown patina, faint casting grain, green bloom in H"""
    n, m, f = fbm(931, 2, 16, 1.3), fbm(932, 10, 90, 1.1), fbm(933, 80, 700, .7); t = np.clip(.5 + .28 * n + .20 * m, 0, 1); c = ramp(t, pick(N=[(0, '#2a1c12'), (.5, '#4a3320'), (1, '#6f5031')], H=[(0, '#1a1f1b'), (.5, '#2c3a33'), (1, '#4d6a5c')], S=[(0, '#8a4a36'), (.5, '#b8694a'), (1, '#d98e62')])) * (1 + .06 * f)[..., None]; g = u01(n * .6 + m * .5, pick(N=.75, H=.1, S=2.), pick(N=1.35, H=.75, S=3.)); c = mix(c, pick(N='#4f6a58', H='#5f8c79', S='#8fc7ae'), g * pick(N=.35, H=.75, S=0.)); return n * .0010 + m * .0006 + f * .00025, c, np.clip(pick(N=.36, H=.55, S=.3) + .07 * m + .04 * f + .25 * g, .15, .95), 1 - g * pick(N=.5, H=.85, S=0.)

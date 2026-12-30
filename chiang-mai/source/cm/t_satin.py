"""satin glazes and gold leaf for the great curved bodies of the stylish set (no mirror coat: a body that turns away from the camera reflected what stands behind it and looked see-through), and the plain paint of the clock tower"""
import numpy as np
from .tex import *
from .tex import mk, C, pick, fbm, fft_noise, ramp, mix, u01, cracks, moss
from .geo import sstep
from .t_neo import celadon, crackle, glaze, aurum
def _satin(f, r0, k=.5):
    h, c, r, m = f(); r = np.asarray(r, float); return h, c, np.clip(r0 + (r - r.mean()) * k, .2, 1), m
@mk('scaleglaze', 1.2, 1.)
def scaleglaze():
    """celadon with its fine crackle, rubbed to a satin sheen: scales, belly plates and head of the nagas"""
    return _satin(celadon, .50)
@mk('petalglaze', 2., 1.)
def petalglaze():
    """the deep crackle glaze of the great petals with a satin surface"""
    return _satin(crackle, .52)
@mk('glazesoft', 2., 1.)
def glazesoft():
    """plain hand-dipped glaze with a satin surface"""
    return _satin(glaze, .52)
@mk('leafgold', 1., .5)
def leafgold():
    """gold leaf on the scales of the naga tails, brushed: it glows but does not mirror"""
    h, c, r, m = _satin(aurum, .50, .8); return h, c, r, m
@mk('paintcrete', 4., 1.)
def paintcrete():
    """smooth concrete under off-white masonry paint, a few years old: roller grain, soft clouds, broad faint rain stains, one or two hair cracks"""
    n, m, f = fbm(5101, 1, 8, 1.5), fbm(5102, 8, 120, 1.1), fbm(5103, 150, 1000, .5); s1, s2 = fbm(5104, 2, 60, 1.4, (1, 5)), fbm(5105, 8, 160, 1.1, (1, 8)); q = fbm(5106, 1, 5, 2.)
    c = ramp(n * .20 + m * .12 + .5, pick(N=[(0, '#d2cfc5'), (.5, '#dfdcd3'), (1, '#e9e7df')], H=[(0, '#7b796d'), (.5, '#929083'), (1, '#a5a295')], S=[(0, '#e8e4da'), (1, '#f7f4ec')])) * (1 + .025 * f)[..., None]; c = c * (1 + .035 * sstep(.5, .62, q))[..., None]
    k = sstep(.15, 1.6, s1 * .9 + s2 * .35 + n * .25); c = mix(c, pick(N='#9b978b', H='#3d3c34', S='#b8b0a4'), k * pick(N=.34, H=.62, S=.2)); cr = cracks(5107, 3, .0016) * pick(N=.30, H=.75, S=0); c = mix(c, c * .55, cr); h = m * .0006 + f * .0004 + n * .0006 - cr * .0012; r = .80 + .03 * f + .05 * k
    if C.st == 'H': c, h, r = moss(c, h, r, 5110, .10)
    return h, c, r, 0

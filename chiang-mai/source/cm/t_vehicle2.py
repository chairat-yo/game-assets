"""materials of the vehicles: clear-coated car paint, tyre wall and tread, printed faces (plates, dials, words), dust film on glass, cast wheels. Pictures come from cm/data/make_vehicle2.py"""
import numpy as np, os, json, math
from .tex import *
from .tex import mk, C, MK, MASK, pick, fbm, fft_noise, u01, uv, ramp, mix, drips, voro, RNG
from .geo import hexc, sstep
from . import t_props                                                             # first, so that the paint below is the one that stays
_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); _Z = {}
VR = {k: tuple(v) for k, v in json.load(open(os.path.join(_D, 'vehicle2.json'))).items()}         # name -> u, v from the top, width, height
def pic(f):
    if f not in _Z:
        import OpenImageIO as oi
        _Z[f] = oi.ImageBuf(os.path.join(_D, f)).get_pixels(oi.FLOAT)
    a = _Z[f]; R = C.R; n = a.shape[0]
    if n % R == 0: q = n // R; return a.reshape(R, q, R, q, -1).mean((1, 3)).astype(np.float32)
    i = np.minimum((np.arange(R) + .5) * n / R, n - 1).astype(int); return a[np.ix_(i, i)].astype(np.float32)
def _coat(gl):
    """painted car body, white: the tint gives the colour. gl: even gloss of the clean paint. Horror: clear coat chalked and lifted in patches, rust blooms with a brown halo and blisters, dirt that ran down"""
    n, m, f, w = fbm(6001, 1, 20, 1.3), fbm(6002, 10, 200, 1.1), fbm(6003, 90, 900, .7), fbm(6004, 3, 12, 1.2); du = u01(fbm(6005, 1, 12, 1.2), -.1, 1.)
    if C.st != 'H':
        c = ramp(n * .10 + .6, pick(N=[(0, '#eceae5'), (1, '#f8f7f4')], S=[(0, '#fbf3f3'), (1, '#ffffff')], H=None)); c = mix(c, '#cabfa9', du * pick(N=.05, S=0, H=0)); return w * .00016 + f * .000004, c, np.clip(gl + n * .008 + m * .004 + du * pick(N=.035, S=0, H=0), .04, 1), 0
    q = fbm(6006, 2, 240, 1.35); rs = u01(q + f * .10, .62, .74); bub = u01(q, .44, .62) * (1 - rs); halo = u01(q, .30, .66) * (1 - rs); pe = u01(fbm(6007, 1, 90, 1.5) + f * .06, .16, .22); ed = np.exp(-((fbm(6007, 1, 90, 1.5) + f * .06 - .19) / .03) ** 2)
    c = ramp(n * .14 + .55 + m * .05, [(0, '#a09b8f'), (1, '#cbc7bb')]); c = mix(c, c * .80 + .13, pe * .55); c = mix(c, '#8e8674', du * .34); c = mix(c, '#7d5636', halo * .55); c = mix(c, c * .62, bub * .8); rc = ramp(f * .30 + m * .32 + .5, [(0, '#24150e'), (.5, '#653a22'), (1, '#a2683c')]); c = mix(c, rc, rs); d = drips(6008); c = mix(c, c * hexc('#5c5140'), np.clip(d * .75, 0, 1))
    return w * .0006 + f * .00001 + bub * (.0005 + .0004 * m) + ed * .00006 - rs * .0005 + rs * f * .0004, c, np.clip(.36 + n * .05 + pe * .26 + du * .14 + rs * .5 + bub * .2 + d * .15, .1, 1), 0
def carpaint():
    """paint of strong colour (red buses, tuk-tuks). Its roughness of .33 is measured, not guessed: from .05 to .28 the render mirrors the pale haze at flat angles and a red side turns pink, at .33 it keeps its red"""
    return _coat(pick(N=.31, S=.2, H=0))
MK['carpaint'] = (2., 1., carpaint)                                             # takes the place of the first draft in t_props.py on purpose (same name: scene.py recolours it, mkmat.py gives it the clear coat)
@mk('carcoat', 2., 1.)
def carcoat():
    """fresh clear coat of white, silver, grey and bronze cars: crisp reflections"""
    return _coat(pick(N=.085, S=.10, H=0))
@mk('sidewall', 1., 1.)
def sidewall():
    """tyre wall: one picture is half a turn (u), v from the bead to the shoulder. Raised letters, bands of fine ribs, road dust in the hollows, brown bloom"""
    U, W = uv(); v = 1 - W; a = pic('vehicle2_W.png')[..., 0]; n, f, m = fbm(6011, 2, 60, 1.2), fbm(6012, 60, 900, .7), fbm(6013, 6, 200, 1.)
    rib = (sstep(.66, .67, v) - sstep(.77, .78, v)) * (.5 + .5 * np.sin(U * 2 * np.pi * 190)); ri2 = (sstep(.235, .24, v) - sstep(.285, .29, v)) * (.5 + .5 * np.sin(v * 2 * np.pi * 60)); ln = sum(np.exp(-((v - q) / .006) ** 2) for q in (.13, .22, .30, .645, .79)); lug = sstep(.86, .885, v) * (np.abs((U * 34) % 1 - .5) < .17); h = a * .0022 + rib * .0011 + ri2 * .001 + ln * .0016 - lug * .0050 + f * .00012
    du = np.clip(pick(N=.42, H=1., S=0) * (u01(n, -.8, 1.) * (.45 + .75 * sstep(.55, 1., v)) + .25 * (1 - a) * u01(m, 0, 1.)), 0, 1); c = ramp(.45 + n * .10 + f * .06 + a * .10 + rib * .06, pick(N=[(0, '#151516'), (1, '#3a3937')], H=[(0, '#131211'), (1, '#3a3630')], S=[(0, '#24101e'), (1, '#573048')])); c = mix(c, pick(N='#6b6153', H='#5a4f3f', S='#573048'), du * .55); c = mix(c, '#0a0a0a', lug * .7)
    cr = u01(-np.abs(((U * 60 + fbm(6014, 3, 90, 1.1) * 1.2) % 1) - .5), -.03, 0) * pick(N=0, H=.7, S=0) * sstep(.25, .5, v); c = mix(c, '#080707', cr); return h - cr * .0012, c, np.clip(pick(N=.62, H=.86, S=.6) + n * .05 - a * .10 + du * .22, .2, 1), 0
@mk('cartread', 1., .5)
def cartread():
    """tyre tread of a road pattern: v across the whole width, one picture is four pitches (27 cm) long. Four round grooves are in the mesh; here are sipes, slanted cuts and the lugs of the shoulders"""
    U, W = uv(); v = W; n, f = fbm(6021, 2, 60, 1.2), fbm(6022, 60, 700, .7); x = np.abs(v - .5) * 2; sg = np.sign(v - .5); p = U * 4
    cut = lambda k, s, w, ph=0.: 1 - sstep(w, w * 1.9, np.abs(((p * k + s * v * 4 + ph) % 1) - .5) / k)
    sh = sstep(.70, .72, x) * cut(1, .22, .075) + sstep(.70, .72, x) * cut(2, .22, .018, .25) * .7; md = (sstep(.40, .42, x) - sstep(.66, .67, x)) * np.maximum(cut(1, 1.05, .055), cut(3, 1.05, .014) * .6); ce = (1 - sstep(.33, .35, x)) * np.maximum(cut(1, -.8, .040, .5) * (np.abs(x - .20) < .13), cut(3, -.8, .013) * .6); g = np.clip(sh + md + ce, 0, 1)
    c = ramp(.46 + n * .10 + f * .10 - g * .45, pick(N=[(0, '#0b0b0b'), (.5, '#2b2a28'), (1, '#4c4841')], H=[(0, '#090908'), (.5, '#2a2621'), (1, '#4c443a')], S=[(0, '#24101e'), (.5, '#3A1A30'), (1, '#573048')])); return -g * .006 + f * .0002, c, .86 + f * .04, 0
@mk('carprint', 1., 1., mask=True)
def carprint():
    """number plates with stamped letters, dials, words of the sign writer"""
    p, e = pic('vehicle2_P.png'), pic('vehicle2_E.png')[..., 0]; c, a = p[..., :3], p[..., 3]; n, f = fbm(6031, 6, 200, 1.1), fbm(6032, 100, 900, .7); fa = pick(N=.04, H=.34, S=0); c = c * (1 - fa) + fa * np.array(pick(N=(.76, .73, .67), H=(.32, .29, .24), S=(1, 1, 1))); d = np.clip(drips(6033) * pick(N=.12, H=.8, S=0) + u01(n, .3, 1.1) * pick(N=.12, H=.6, S=0), 0, .9); c = mix(c, c * hexc('#6b6250'), d); r = u01(n + f * .3, pick(N=2., H=.62, S=9), pick(N=2.2, H=.76, S=10)); c = mix(c, mix('#6d6a64', '#5d3520', u01(f)), r)
    return e * .0014 + f * .00002 - r * .0002, np.clip(c, 0, 1), np.clip(pick(N=.34, H=.7, S=.4) + d * .3 + r * .3, 0, 1), 0, a
@mk('carfilm', 1., 1., mask=True)
def carfilm():
    """dust on glass as fine grains (cut-out). Left half of the picture: windscreen with the arcs that two wipers keep clean; right half: side and rear glass, thicker along the lower edge"""
    U, W = uv(); v = 1 - W; n, m = fbm(6041, 1, 30, 1.3), fbm(6042, 8, 200, 1.); g = fbm(6043, 160, 1000, .25); g2 = fbm(6044, 60, 420, .4); x = (U * 2) % 1; left = U < .5; b = np.exp(-v / .10) * .5 + np.exp(-(1 - v) / .05) * .25 + np.exp(-np.minimum(x, 1 - x) / .035) * .35
    sw = np.zeros_like(U)
    for px, r0, r1, a0, a1 in ((.30, .14, .96, 14, 118), (.74, .10, .80, 22, 160)): dx, dy = (x - px) * 1.9, v + .06; r = np.hypot(dx, dy); an = np.degrees(np.arctan2(dy, dx)); sw = np.maximum(sw, sstep(r0, r0 + .02, r) * (1 - sstep(r1 - .012, r1, r)) * sstep(a0, a0 + 1.5, 180 - an if px < .5 else 180 - an) * (1 - sstep(a1 - 1.5, a1, 180 - an)))
    k = pick(N=.10, H=.46, S=0); d = k * (.75 + .55 * n + .25 * m) + pick(N=.20, H=.40, S=0) * b + pick(N=.0, H=.22, S=0) * u01(drips(6045), .2, 1.); d = np.where(left, d * (1 - sw * pick(N=.92, H=.30, S=1)) + pick(N=.05, H=.1, S=0) * (np.exp(-((sw - .5) / .22) ** 2)), d); q = .5 + .36 * (g + .5 * g2)
    a = sstep(-.10, .10, np.clip(d, 0, .97) - q); c = mix(pick(N='#b9ad98', H='#6f6652', S='#ffffff'), pick(N='#8f8575', H='#3f392d', S='#ffffff'), u01(m)); return a * .00005, c, np.full_like(a, .92), 0, a * pick(N=.55, H=.9, S=0)
@mk('castwheel', .5, .5)
def castwheel():
    """painted cast aluminium of car wheels, pale: fine sparkle, brake dust in the corners comes from the tint"""
    n, m, f = fbm(6051, 2, 40, 1.2), fbm(6052, 20, 300, 1.), fbm(6053, 120, 900, .4); rs = u01(m + n * .5, pick(N=3., H=.75, S=9), pick(N=3.4, H=1.2, S=10)); c = ramp(.6 + n * .10 + f * .05, pick(N=[(0, '#b4b6b8'), (1, '#dcdddd')], H=[(0, '#6b675e'), (1, '#a19c90')], S=[(0, '#dfe4ee'), (1, '#ffffff')])); c = mix(c, ramp(f * .3 + .5, [(0, '#8c877c'), (1, '#d4d0c4')]), rs)
    return f * .000012 + m * .00002 + rs * .0002, c, np.clip(pick(N=.27, H=.55, S=.2) + n * .04 + rs * .3, .05, 1), np.clip(pick(N=.62, H=.35, S=.8) - rs * .5, 0, 1)

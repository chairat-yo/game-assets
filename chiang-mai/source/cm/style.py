"""what changes between the three styles"""
import numpy as np
class S:
    def __init__(s, k, lod=0):
        s.k = k; s.lod = lod; q = dict(N=0, H=1, S=2)[k]; f = lambda *a: a[q]; s.pick = lambda N, H, S: (N, H, S)[q]
        s.bev = f(1., 1., 2.6)                                                # bevel width factor
        s.tile = f((.17, .165, .021), (.17, .165, .021), (.32, .26, .042))       # roof tile: width, visible length, thickness
        s.lose = f(.0, .085, .0); s.slip = f(.012, .05, .02)                    # missing and shifted tiles
        s.sag = f(.015, .24, .0); s.curve = f(.32, .28, .78)                      # sagging ridge; hollow of the roof slopes
        s.brick = f((.285, .056, .013), (.285, .056, .013), (.44, .125, .026)); s.bjit = f(1., 2.3, 1.); s.erode = f(.02, .13, .0)
        s.orn = f(1., 1., 1.4); s.flick = f(.05, .0, .34)   # upturned eaves
        s.lean = f(0, .010, 0)                                                # size of finials and ornament
        s.rng = np.random.default_rng(dict(N=1, H=2, S=3)[k])
    def tints(s, n, a=.16, hue=.04):
        g = s.rng; v = 1 + (g.random(n) - .5) * 2 * a * s.pick(1, 1.25, .8); h = (g.random((n, 3)) - .5) * 2 * hue; return np.clip(v[:, None] * (1 + h), .3, 1.6)
    def n(s, a, lo=6):
        """segment count for the current level of detail"""
        return max(lo, int(a / (1, 2, 4)[s.lod]))

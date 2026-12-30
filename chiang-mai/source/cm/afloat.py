"""S: height of the combed water (River_Water) at a place, so that things float on the wave they stand on. River_Water swings about 6 cm up and down; a thing put at one fixed height hovers over every trough.
from cm.afloat import surf;  s.put('Krathong_A', x, y, 0, 2.2, z0 + surf(x, y))      z0: height at which the water tiles are put, o: middle of any one tile, r: radius that the thing covers"""
import numpy as np
_H = []
def _field():
    if not _H:
        from . import assets as A, geo as G
        A.load(); f = A.NEO['River_Water'](A.S('S', 0)); g = f.v[np.unique(np.where(f.f < 0, f.f[:, [2]], f.f)[f.m != G.mid('aurum')])]; i = np.rint((g[:, 0] + 8) / .0625).astype(int); j = np.rint((g[:, 1] + 8) / .0625).astype(int); z = np.full((257, 257), np.nan); z[i, j] = g[:, 2]; _H.append(z[:256, :256])
    return _H[0]
def surf(x, y, r=.12, o=(0., 0.)):
    z = _field(); a = np.linspace(-1, 1, max(3, int(r / .1) * 2 + 1)); X, Y = np.meshgrid(a, a); k = np.hypot(X, Y) <= 1.01; i, j = np.floor((x + X[k] * r - o[0] + 8) / .0625).astype(int) % 256, np.floor((y + Y[k] * r - o[1] + 8) / .0625).astype(int) % 256; return float(np.nanmean(z[i, j]))

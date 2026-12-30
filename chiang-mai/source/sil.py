"""silhouette check: black shapes of assets next to each other. py.sh sil.py out.png "N:Asset" "S:Asset" ... [az=20] [px=260]"""
import sys, math, numpy as np
from cm import assets as A
from cm.geo import *
import OpenImageIO as oi
a = [x for x in sys.argv[1:] if '=' not in x]; kw = dict(x.split('=') for x in sys.argv[1:] if '=' in x); px = int(kw.get('px', 260)); az = math.radians(float(kw.get('az', 20))); out, items = a[0], a[1:]; rows = []; g = np.random.default_rng(1)
for it in items:
    k, n = it.split(':'); p = A.build(n, k, 1); F = np.asarray(p.f); T = np.concatenate([F[:, [0, 1, 2]], F[F[:, 3] >= 0][:, [0, 2, 3]]]); V = p.v @ np.array([[math.cos(az), 0, 0], [math.sin(az), 0, 0], [0, 1, 0]]) if False else np.c_[p.v[:, 0] * math.cos(az) + p.v[:, 1] * math.sin(az), p.v[:, 2]]; t = V[T]; e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; ar = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) + 1e-9; i = g.choice(len(t), 900000, p=ar / ar.sum()); r = np.sqrt(g.random((900000, 1))); s = g.random((900000, 1)); P = np.r_[t[i, 0] * (1 - r) + t[i, 1] * r * (1 - s) + t[i, 2] * r * s, V]; lo, hi = P.min(0), P.max(0); sc = (px - 24) / max(hi - lo); q = ((P - (lo + hi) / 2 * [1, 0] - [0, lo[1]]) * sc + [px / 2, 12]).astype(int); m = np.ones((px, px), np.float32); m[np.clip(px - 1 - q[:, 1], 0, px - 1), np.clip(q[:, 0], 0, px - 1)] = .06; rows.append(m)
c = int(kw.get('cols', len(rows))); R = [np.concatenate((rows[i:i + c] + [np.ones((px, px), np.float32)] * c)[:c], 1) for i in range(0, len(rows), c)]; im = np.repeat(np.concatenate(R, 0)[..., None], 3, 2); w = oi.ImageOutput.create(out); w.open(out, oi.ImageSpec(im.shape[1], im.shape[0], 3, 'uint8')); w.write_image((im * 255).astype(np.uint8)); w.close(); print(out, im.shape)

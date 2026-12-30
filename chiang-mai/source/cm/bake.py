"""cheap ambient occlusion and ground dirt per vertex, and box collision, both from one voxel grid"""
import numpy as np
from . import geo as G
def samples(p, step):
    """points spread over every face, about one per step"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; e = np.maximum(np.linalg.norm(P[:, 1] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 3], axis=1)); w = np.maximum(np.linalg.norm(P[:, 3] - P[:, 0], axis=1), np.linalg.norm(P[:, 2] - P[:, 1], axis=1)); a, b = np.minimum(np.ceil(e / step), 400).astype(int) + 1, np.minimum(np.ceil(w / step), 400).astype(int) + 1; o = []
    key = a * 1000 + b
    for k in np.unique(key):
        q = P[key == k]; na, nb = k // 1000, k % 1000; s, t = np.meshgrid(np.linspace(0, 1, na), np.linspace(0, 1, nb), indexing='ij'); s, t = s.ravel(), t.ravel(); W = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1).astype(np.float32); o.append(np.einsum('sc,fcx->fsx', W, q.astype(np.float32)).reshape(-1, 3))
    return np.concatenate(o)
def grid(p, vox, ground=True):
    lo = p.v.min(0) - vox * 2; n = np.ceil((p.v.max(0) + vox * 2 - lo) / vox).astype(int) + 1; g = np.zeros(n, np.float32); q = np.floor((samples(p, vox * .8) - lo) / vox).astype(int); q = np.clip(q, 0, n - 1); g[q[:, 0], q[:, 1], q[:, 2]] = 1; return g, lo
def boxblur(g, r):
    for a in range(3):
        c = np.cumsum(np.concatenate([np.zeros_like(np.take(g, [0], a)), g], a), a, dtype=np.float32); n = g.shape[a]; i = np.arange(n); g = (np.take(c, np.minimum(i + r + 1, n), a) - np.take(c, np.maximum(i - r, 0), a)) / (2 * r + 1)
    return g
def ao(p, floor=True):
    """1 = open, towards 0 = tucked away"""
    ext = np.ptp(p.v, axis=0); vox = max(.03, float((ext.prod() / 4e6) ** (1 / 3)) if ext.min() > .05 else .03, ext.max() / 420); g, lo = grid(p, vox)
    N = G.normals(p); z0 = p.v[:, 2].min(); o = np.ones(len(p.v), np.float32)
    for r, k in ((1, .55), (3, .8), (8, 1.1)):
        b = boxblur(g, r); q = np.floor((p.v + N * vox * (r + 1.2) - lo) / vox).astype(int); q = np.clip(q, 0, np.array(g.shape) - 1); d = b[q[:, 0], q[:, 1], q[:, 2]]; o *= 1 - np.clip(d * k * (1.6 + r * .35), 0, .62)
    if floor: h = p.v[:, 2] - z0; o *= 1 - .22 * np.exp(-h / .35) * (N[:, 2] < .7)
    return np.clip(o ** .8, .12, 1)
def boxes(p, vox=None, nmax=48):
    """greedy boxes that cover the solid voxels, biggest first"""
    ext = np.ptp(p.v, axis=0); vox = vox or max(.10, ext.max() / 72); g, lo = grid(p, vox); s = g > 0
    for a in (0, 1):                                                          # close small gaps, fill what is walled in from both sides in a column
        s = s | (np.roll(s, 1, a) & np.roll(s, -1, a))
    o = []; left = s.sum()
    while len(o) < nmax and s.sum() > left * .06:
        best = None
        for z in range(0, s.shape[2], max(1, s.shape[2] // 24)):
            L = s[:, :, z]
            if not L.any(): continue
            H = np.zeros(L.shape[1], int)
            for x in range(L.shape[0]):                                       # largest rectangle in the layer
                H = np.where(L[x], H + 1, 0); st = []
                for y in range(len(H) + 1):
                    h = H[y] if y < len(H) else 0; k = y
                    while st and st[-1][1] >= h:
                        k0, h0 = st.pop(); A = h0 * (y - k0)
                        if h0 and (best is None or A > best[0]): best = (A, x - h0 + 1, x + 1, k0, y, z)
                        k = k0
                    st.append((k, h))
        if best is None: break
        _, x0, x1, y0, y1, z = best; z0 = z1 = z; ok = lambda w: 0 <= w < s.shape[2] and s[x0:x1, y0:y1, w].mean() > .86
        while ok(z1 + 1): z1 += 1
        while ok(z0 - 1): z0 -= 1
        s[x0:x1, y0:y1, z0:z1 + 1] = False; o.append((lo + np.array([x0, y0, z0]) * vox, lo + np.array([x1, y1, z1 + 1]) * vox))
    return o

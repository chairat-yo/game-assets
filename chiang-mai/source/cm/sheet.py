"""contact sheets. python -m cm.sheet tex <dir> <style letter> out.jpg [names]  |  img out.jpg cols width a.png b.png ..."""
import sys, os, numpy as np, OpenImageIO as oi
from .tex import save
def load(p, w=None, h=None):
    b = oi.ImageBuf(p); assert not b.has_error, b.geterror()
    if w: b = oi.ImageBufAlgo.resize(b, roi=oi.ROI(0, w, 0, h or w))
    return b.get_pixels(oi.FLOAT)[..., :3]
def lit(d, st, n, w):
    c, nn, o = [load(next(q for q in (f'{d}/T_CM_{st}_{n}_{k}.jpg', f'{d}/T_CM_{st}_{n}_{k}.png') if os.path.exists(q)), w) for k in ('BC', 'N', 'ORM')]; N = nn * 2 - 1; N[..., 1] *= -1; N /= np.linalg.norm(N, axis=-1, keepdims=True); L = np.array([-.55, .6, .6]); L = L / np.linalg.norm(L); V = np.array([0, 0, 1.]); H = (L + V) / np.linalg.norm(L + V); a = np.maximum(o[..., 1], .05) ** 2; nh = np.clip(N @ H, 0, 1); D = a * a / (np.pi * ((nh * nh * (a * a - 1) + 1) ** 2)); lin = c ** 2.2; m = o[..., 2:]; df = np.clip(N @ L, 0, 1)[..., None]; s = np.clip(D * .25, 0, 4)[..., None] * df * (.04 * (1 - m) + lin * m); q = lin * (1 - m * .75) * (df * 1.5 + .35 * o[..., :1]) + s * 2; return np.clip(q, 0, 1) ** (1 / 2.2)
def grid(I, cols):
    h = max(i.shape[0] for i in I); w = max(i.shape[1] for i in I); r = -(-len(I) // cols); S = np.ones((r * h, cols * w, 3)) * .1
    for k, i in enumerate(I): y, x = k // cols * h, k % cols * w; S[y:y + i.shape[0], x:x + i.shape[1]] = i
    return S
def main(a):
    if a[0] == 'tex':
        d, st, out = a[1:4]; names = a[4:] or sorted(f.split('_')[3] for f in os.listdir(d) if '_BC.' in f); save(out, grid([lit(d, st, n, 230) for n in names], 8), 90); print(' '.join(names))
    else:
        out, cols, w = a[1], int(a[2]), int(a[3]); I = []
        for p in a[4:]: b = oi.ImageBuf(p); s = b.spec(); I.append(load(p, w, round(w * s.height / s.width)))
        save(out, grid(I, cols), 90)
if __name__ == '__main__': main(sys.argv[1:])

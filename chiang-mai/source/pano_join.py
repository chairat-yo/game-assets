"""six EXR views -> one 360 degree picture for the viewer, brightness stored as a logarithm:  ./py.sh pano_join.py N H S   (value = 2 ** (pixel * 14 - 9)); works in strips, so it needs little memory"""
import sys, os, numpy as np, OpenImageIO as oiio
HERE = os.path.dirname(os.path.abspath(__file__)); W, H, B = 4096, 2048, 128; F = np.float32
VIEW = dict(px=((1, 0, 0), (0, 0, 1)), nx=((-1, 0, 0), (0, 0, 1)), py=((0, 1, 0), (0, 0, 1)), ny=((0, -1, 0), (0, 0, 1)), up=((0, 0, 1), (0, -1, 0)), dn=((0, 0, -1), (0, 1, 0)))
def bil(im, u, v):
    h, w, _ = im.shape; x = np.clip(u * w - .5, 0, w - 1.001); y = np.clip(v * h - .5, 0, h - 1.001); i, j = x.astype(np.int32), y.astype(np.int32); a, b = (x - i)[..., None], (y - j)[..., None]; return (im[j, i] * (1 - a) + im[j, i + 1] * a) * (1 - b) + (im[j + 1, i] * (1 - a) + im[j + 1, i + 1] * a) * b
os.makedirs(f'{HERE}/../viewer/env', exist_ok=True); lon = ((np.arange(W) + .5) / W * 2 * np.pi - np.pi).astype(F); lat = (np.pi / 2 - (np.arange(H) + .5) / H * np.pi).astype(F)
for k in sys.argv[1:]:
    I = {q: np.asarray(oiio.ImageBuf(f'{HERE}/work/pano/{k}_{q}.exr').get_pixels(oiio.FLOAT))[..., :3] for q in VIEW}; e8 = np.zeros((H, W, 3), np.uint8); rng = np.random.default_rng(1); mean, top = np.zeros(3), 0.
    for s in range(0, H, B):                                                                  # middle of the picture looks along +y, +x is to the right of it
        LO, LA = np.meshgrid(lon, lat[s:s + B]); D = np.stack([np.sin(LO) * np.cos(LA), np.cos(LO) * np.cos(LA), np.sin(LA)], -1).astype(F); out = np.zeros(D.shape, F); ax = [q for q in VIEW]; z = np.stack([D @ np.array(VIEW[q][0], F) for q in ax], -1); best = z.argmax(-1)
        for n, q in enumerate(ax):
            m = best == n
            if m.any(): d, u = (np.array(t, F) for t in VIEW[q]); r = np.cross(d, u); P = D[m]; zz = P @ d; out[m] = bil(I[q], .5 + .5 * (P @ r) / zz, .5 - .5 * (P @ u) / zz)
        e = np.clip((np.log2(np.maximum(out, 2 ** -9.)) + 9) / 14, 0, 1); e8[s:s + B] = np.clip(e * 255 + rng.random(e.shape, dtype=F), 0, 255).astype(np.uint8); mean += out.reshape(-1, 3).mean(0) * len(out) / H; top = max(top, float(out.max()))
    b = oiio.ImageBuf(oiio.ImageSpec(W, H, 3, 'uint8')); b.set_pixels(oiio.ROI(), e8); b.specmod().attribute('Compression', 'jpeg:91'); b.specmod().attribute('jpeg:subsampling', '4:4:4'); f = f'{HERE}/../viewer/env/{k}.jpg'; b.write(f); print(k, 'mean', mean.round(3), 'max', round(top, 1), os.path.getsize(f) // 1024, 'KB')

"""Hand-designed, all-quad edge flow shared by every capybara.

The body is a tube of 22 rings x 20 sides. Patches of that tube are removed and
replaced by concentric loops for the eyes, ears, mouth, nostrils and legs, so the
loops follow the parts that deform. Because the layout never changes, all
characters share topology, UVs, weights and shape keys."""
import numpy as np
from shapes import *

K = 20          # sides of the body tube
R = 22          # rings, rump (0) to muzzle front (21)
HIND, FRONT = (1, 4), (6, 9)
EAR, EYE = (12, 14), (14, 17)
LEG_K, EAR_K, EYE_K = (6, 9), (1, 3), (2, 5)
MOUTH_K = 5     # cap row (as ring index) above the mouth: faces between k=5 and k=6
CW, CH = 6, 4   # end caps are 6 x 4 quads


def lerp(a, b, t): return A(a, float) + (A(b, float) - A(a, float)) * t


class Cage:
    def __init__(self, C):
        self.C = C; self.s = scale_of(C)
        self.p = []; self.tag = []; self.free = []; self.f = []; self.part = []
        self.build()

    def v(self, p, tag="skin", free=False):
        self.p.append(np.asarray(p, float)); self.tag.append(tag); self.free.append(free)
        return len(self.p) - 1

    def q(self, a, b, c, d, part="skin"):
        self.f.append((a, b, c, d)); self.part.append(part)

    def bridge(self, a, b, part="skin", flip=False):
        n = len(a)
        for i in range(n):
            j = (i + 1) % n
            self.q(*((a[i], a[j], b[j], b[i]) if not flip else (a[i], b[i], b[j], a[j])), part=part)

    def rings(self):
        C = self.C; s = self.s
        r, m, c, n, k = (A(C[x][0], float) for x in ("rump", "mid", "chest", "neck", "skull"))
        mz, mh, _ = C["muzzle"]; mz = A(mz, float); fy = mz[1] - mh[1]
        hy, fyl = C["hind"][0][1], C["front"][0][1]; hr, fr = C["hind"][1], C["front"][1]
        ey, er = C["eye"][0][1], C["eye"][1]; ay = C["ear"][0][1]
        rows = []
        zc = lambda y: np.interp(-y, [-r[1], -m[1], -c[1]], [r[2], m[2], c[2]])
        rows.append((r[1] + C["rump"][1] * .62, r[2], 0))
        for t in (1.25, .42, -.42, -1.25): rows.append((hy + hr * t, zc(hy + hr * t), 0))
        mid = (hy - hr * 1.25 + fyl + fr * 1.25) / 2; rows.append((mid, zc(mid), 0))
        for t in (1.25, .42, -.42, -1.15): rows.append((fyl + fr * t, zc(fyl + fr * t) + (.012 * s if t < 0 else 0), (0, 4, 12, 22)[[1.25, .42, -.42, -1.15].index(t)]))
        a = lerp((0, rows[-1][0], rows[-1][1]), (0, ay + .02 * s, k[2] - .035 * s), .42); rows.append((a[1], a[2], 32))
        a = lerp((0, rows[9][0], rows[9][1]), (0, ay + .02 * s, k[2] - .035 * s), .78); rows.append((a[1], a[2], 27))
        rows.append((ay + .020 * s, k[2] - .03 * s, 16)); rows.append((ay - .032 * s, k[2] - .02 * s, 8))
        for t in (1.75, .60, -.60, -1.75): rows.append((ey + er * t, lerp(k, mz, .45)[2], 2))
        y0 = rows[-1][0]
        for t in (.30, .58, .82, 1.0): rows.append((y0 + (fy + .045 * s - y0) * t, mz[2] - .012 * s, 0))
        return rows

    def grid_cap(self, ring, depth_dir, f, tag, part, skip=(), flip=False):
        """Fill a 20-gon with a 6x4 quad grid. Returns grid[row][col]."""
        P = lambda k: ring[k % K]
        g = [[None] * (CW + 1) for _ in range(CH + 1)]
        for c in range(CW + 1): g[0][c] = P(c - 3); g[CH][c] = P(13 - c)
        for i in range(CH + 1): g[i][CW] = P(3 + i); g[i][0] = P(-3 - i)
        X = lambda i, c: self.p[g[i][c]]
        cen = np.mean([self.p[i] for i in ring], 0)
        for i in range(1, CH):
            for c in range(1, CW):
                u, w = c / CW, i / CH
                co = (1 - w) * X(0, c) + w * X(CH, c) + (1 - u) * X(i, 0) + u * X(i, CW) \
                    - ((1 - u) * (1 - w) * X(0, 0) + u * (1 - w) * X(0, CW) + (1 - u) * w * X(CH, 0) + u * w * X(CH, CW))
                o = cen * .35 + co * .65
                t = march(f, o[None] - A(depth_dir) * .02, A(depth_dir, float)[None], .4)[0]
                g[i][c] = self.v(o + A(depth_dir) * (t - .02), tag, True)
        for i in range(CH):
            for c in range(CW):
                if (i, c) in skip: continue
                a = (g[i][c], g[i][c + 1], g[i + 1][c + 1], g[i + 1][c])
                self.q(*(a if not flip else a[::-1]), part=part)
        return g

    def build(self):
        C, s = self.C, self.s
        ftorso = lambda p: surface(C, p, "torso"); fall = lambda p: surface(C, p)
        self.fall = fall
        # ---- tube
        T = np.zeros((R, K), int); ringc = []
        for r, (y, z, pitch) in enumerate(self.rings()):
            a = np.radians(pitch); up = A([0, np.sin(a), np.cos(a)]); side = A([1., 0, 0])
            c = A([0, y, z]); ringc.append(c)
            th = 2 * np.pi * np.arange(K)[:, None] / K; d = side * np.sin(th) + up * np.cos(th)
            q = c + d * march(ftorso, c[None], d, .7)[:, None]
            T[r] = [self.v(x, "tube", True) for x in q]
        self.T = T
        def in_patch(r, k):
            for (r0, r1), (k0, k1) in ((HIND, LEG_K), (FRONT, LEG_K), (EAR, EAR_K), (EYE, EYE_K)):
                if r0 <= r < r1 and (k0 <= k < k1 or k0 <= K - 1 - k < k1): return True
            # mouth wraps two faces round each side of the muzzle
            return r >= R - 3 and (k == MOUTH_K or K - 1 - k == MOUTH_K)
        for r in range(R - 1):
            for k in range(K):
                if not in_patch(r, k):
                    self.q(T[r, k], T[r, (k + 1) % K], T[r + 1, (k + 1) % K], T[r + 1, k])
        # ---- end caps
        self.B = self.grid_cap(list(T[0]), (0, 1, 0), ftorso, "tube", "skin", flip=False)
        mrow = MOUTH_K - 3
        nost = [(0, 1), (0, CW - 2)]
        G = self.grid_cap(list(T[R - 1]), (0, -1, 0), ftorso, "tube", "skin",
                          skip=[(mrow, c) for c in range(CW)] + nost, flip=True)
        self.G = G
        self.legs(T); self.eyes(T); self.ears(T); self.mouth(T, G, mrow); self.nostrils(G, nost)
        self.p = np.array(self.p); self.free = np.array(self.free)
        self.drop_unused(); self.relax(); self.orient(); self.unfold()

    def patch_ring(self, T, rr, kk, sx):
        """Perimeter of a tube patch, in order; sx=-1 gives the mirrored patch."""
        (r0, r1), (k0, k1) = rr, kk; idx = lambda k: k if sx > 0 else (K - k) % K
        a = [(r0, k) for k in range(k0, k1)] + [(r, k1) for r in range(r0, r1)] \
            + [(r1, k) for k in range(k1, k0, -1)] + [(r, k0) for r in range(r1, r0, -1)]
        return [T[r, idx(k)] for r, k in a]

    def fill(self, ring, n, m, part, flip, tag, free=False, pos=None):
        """Close an n x m perimeter with quads."""
        g = [[None] * (m + 1) for _ in range(n + 1)]; it = iter(ring)
        for k in range(m): g[0][k] = next(it)
        for r in range(n): g[r][m] = next(it)
        for k in range(m, 0, -1): g[n][k] = next(it)
        for r in range(n, 0, -1): g[r][0] = next(it)
        for i in range(1, n):
            for j in range(1, m):
                u, w = j / m, i / n; X = lambda a, b: self.p[g[a][b]]
                co = (1 - w) * X(0, j) + w * X(n, j) + (1 - u) * X(i, 0) + u * X(i, m) \
                    - ((1 - u) * (1 - w) * X(0, 0) + u * (1 - w) * X(0, m) + (1 - u) * w * X(n, 0) + u * w * X(n, m))
                g[i][j] = self.v(co if pos is None else pos(co), tag, free)
        for i in range(n):
            for j in range(m):
                a = (g[i][j], g[i][j + 1], g[i + 1][j + 1], g[i + 1][j])
                self.q(*(a[::-1] if flip else a), part=part)
        return g

    def legs(self, T):
        C, s = self.C, self.s; self.leg_rings = {}
        for name, rr, foot in (("front", FRONT, "foot_f"), ("hind", HIND, "foot_h")):
            (x, y), r, h = C[name]; fw, fl = C[foot]
            for sx in (1, -1):
                ring = self.patch_ring(T, rr, LEG_K, sx); prev = ring; loops = []
                top = h * .62
                for zi, z in enumerate((top, top * .74, top * .50, .066 * s, .034 * s, .008 * s)):
                    fwd = np.clip((.085 * s - z) / (.05 * s), 0, 1)
                    c = A([x * sx, y - fl * .24 * fwd, z]); new = []
                    # rear edge outer->inner, inner edge rear->front, front edge inner->outer
                    an = np.radians(45 + 30 * np.arange(12))
                    d = np.stack([np.cos(an) * sx, np.sin(an), 0 * an], -1)
                    q = c + d * march(lambda p: legs(C, p), c[None], d, .3)[:, None]
                    new = [self.v(x, "leg", zi < 2) for x in q]
                    self.bridge(prev, new, flip=sx < 0); prev = new; loops.append(new)
                cen = np.mean([self.p[i] for i in prev], 0)
                sole = [self.v(cen + (self.p[i] - cen) * A([.72, .72, 0]) + A([0, 0, -cen[2]]), "sole", False) for i in prev]
                self.bridge(prev, sole, flip=sx < 0)
                self.fill(sole, 3, 3, "skin", sx > 0, "sole")
                self.leg_rings[(name, sx)] = loops + [sole]

    def eyes(self, T):
        C, s = self.C, self.s; self.eye_loops = {}
        c0, er = C["eye"]; dirn = A(C["eye_dir"]) / np.linalg.norm(C["eye_dir"])
        for sx in (1, -1):
            c = A(c0) * A([sx, 1, 1]); f = dirn * A([sx, 1, 1])
            side = np.cross([0, 0, 1], f); side /= np.linalg.norm(side); up = np.cross(f, side)
            ring = self.patch_ring(T, EYE, EYE_K, sx)
            loops = []; prev = ring
            # azimuth of each perimeter vertex, seen from in front of the eye
            # patch order: back edge top->bottom, bottom edge back->front, front edge bottom->top, top edge
            back = np.sign(side @ A([0, 1, 0]))
            for li, (rad, el) in enumerate(((1.42, None), (1.17, 64), (1.12, 57), (1.07, 50), (1.03, 47), (.90, 60))):
                new = []
                for i in range(12):
                    an = np.radians(135 + 30 * i)          # 135 = up & back
                    su, uu = -np.cos(an) * back, np.sin(an)
                    if el is None:
                        w = c + (side * su * 1.52 + up * uu * 1.50) * er
                        w = project(lambda p: surface(C, p, "torso"), w[None], 8)[0]
                    else:
                        # almond opening: wide sideways, heavy upper lid
                        e = np.radians(el)
                        xx = np.sin(e) * su * 1.10; yy = np.sin(e) * uu
                        yy *= (C["lid_open"] if uu > 0 else .84)
                        zz = np.sqrt(max(1 - xx * xx - yy * yy, .02))
                        if li == 5: zz *= .55
                        w = c + (side * xx + up * yy + f * zz) * er * rad
                    new.append(self.v(w, f"lid{li}", False))
                self.bridge(prev, new, flip=sx < 0); prev = new; loops.append(new)
            self.eye_loops[sx] = dict(loops=loops, c=c, f=f, side=side, up=up, r=er)

    def ears(self, T):
        C, s = self.C, self.s; self.ear_loops = {}; base, w, h = C["ear"]
        for sx in (1, -1):
            c = project(lambda p: surface(C, p, "torso"), (A(base) * A([sx, 1, 1]))[None], 8)[0]
            up = A([.42 * sx, .20, 1.]); up /= np.linalg.norm(up)
            fw = A([.06 * sx, -1., 0]); fw -= up * (fw @ up); fw /= np.linalg.norm(fw)
            sd = np.cross(up, fw) * sx                       # points outward on both ears
            prev = self.patch_ring(T, EAR, EAR_K, sx); loops = []
            # a round leaf: each loop is an ellipse that starts flat on the head and stands up to
            # become the rim. side radius, loop centre height, loop half height, forward offset, depth
            spec = ((.84, -.08, 0, 0, .66), (1.00, .17, .06, -.12, .62), (1.16, .66, .52, -.32, .60),
                    (1.16, .82, .60, .02, .40), (.92, .80, .46, .16, .30), (.58, .72, .28, -.06, .16))
            for li, (a, hc, hv, fo, b) in enumerate(spec):
                new = []
                for i in range(8):
                    # rear edge inner->outer, outer edge rear->front, front edge outer->inner
                    si = [-.71, 0, .71, 1, .71, 0, -.71, -1][i]; fi = [-.71, -1, -.71, 0, .71, 1, .71, 0][i]
                    q = c + sd * si * a * w + fw * (fo + fi * b) * w + up * h * (hc - fi * hv)
                    if li == 0: q = project(lambda p: surface(C, p, "torso"), q[None], 8)[0]
                    new.append(self.v(q, f"ear{li}", False))
                self.bridge(prev, new, flip=sx < 0, part="skin" if li < 4 else "inner_ear"); prev = new; loops.append(new)
            self.fill(prev, 2, 2, "inner_ear", sx > 0, "ear5")
            self.ear_loops[sx] = dict(loops=loops, c=c, up=up, fw=fw, sd=sd, h=h, w=w)

    def mouth(self, T, G, mrow):
        C, s = self.C, self.s
        P = lambda r, k: T[r, k % K]
        up_ids = [P(R - 3, -MOUTH_K), P(R - 2, -MOUTH_K)] + [G[mrow][c] for c in range(CW + 1)] + [P(R - 2, MOUTH_K), P(R - 3, MOUTH_K)]
        lo_ids = [P(R - 3, -MOUTH_K - 1), P(R - 2, -MOUTH_K - 1)] + [G[mrow + 1][c] for c in range(CW + 1)] + [P(R - 2, MOUTH_K + 1), P(R - 3, MOUTH_K + 1)]
        ring = up_ids + lo_ids[::-1]                          # -x to +x on top, back below
        mz, mh, _ = C["muzzle"]; wm = C["mouth_w"]; f = lambda p: surface(C, p, "torso")
        piv = A([0, mz[1] + .055 * s, 0])
        def at(t, dz, grow):
            """t in -1..1 along the lip line."""
            psi = t * (wm + grow)
            z = C["mouth_z"] + C["smile"] * abs(t) ** 2.2 - .005 * s * np.cos(t * np.pi * 1.1) * (abs(t) < .45) + dz
            o = piv + A([0, 0, z]); d = A([np.sin(psi), -np.cos(psi), 0])
            return o + d * march(f, o[None], d[None], .5)[0], d
        n = 11; ts = np.linspace(-1, 1, n); prev = ring; self.mouth_loops = []
        spec = (  # half height, corner growth, push inward
            (.0300, .34, 0), (.0125, .14, -.0030), (None, .02, 0), (None, 0, 0), (.0290, -.04, .050), (.0270, -.10, .105))
        for li, (hz, grow, inward) in enumerate(spec):
            new = []
            for sgn, seq in ((1, ts), (-1, ts[::-1])):
                for t in seq:
                    if hz is None:                    # lips meet: the upper one closes just in front of the lower
                        q, d = at(t, {(2, 1): -.0058, (2, -1): .0034, (3, 1): -.0030, (3, -1): -.0010}[(li, sgn)] * s, grow)
                        push = {(2, 1): .0022, (2, -1): .0062, (3, 1): .0150, (3, -1): .0170}[(li, sgn)]; new.append(self.v(q - d * push * s, f"lip{li}", False)); continue
                    taper = 1 - (.40 if li == 0 else .55) * abs(t) ** 4
                    q, d = at(t, sgn * hz * s * taper, grow); new.append(self.v(q - d * inward * s * (1 if li > 2 else 1 - abs(t) ** 3), f"lip{li}", False))
            self.bridge(prev, new, part="skin" if li < 3 else "mouth", flip=True); prev = new; self.mouth_loops.append(new)
        for i in range(n - 1):
            self.q(prev[i], prev[2 * n - 1 - i], prev[2 * n - 2 - i], prev[i + 1], part="mouth")

    def nostrils(self, G, cells):
        C, s = self.C, self.s; nx, nz = C["nostril"]; f = lambda p: surface(C, p, "torso")
        self.nostril_ids = []
        for (i, c) in cells:
            ring = [G[i][c], G[i][c + 1], G[i + 1][c + 1], G[i + 1][c]]
            sx = 1 if c >= CW / 2 else -1; prev = ring
            o = A([nx * sx, 0, nz]); fy = C["muzzle"][0][1]
            for vi, (ax, az) in zip(ring, ((-1, 1), (1, 1), (1, -1), (-1, -1))):     # centre the surrounding cell on the nostril
                p0 = A([o[0] + ax * .0310 * s, fy, o[2] + (az * .0275 + .005 * ax * sx) * s])
                self.p[vi] = p0 - A([0, march(f, p0[None], A([[0, -1., 0]]), .4)[0], 0]); self.free[vi] = False; self.tag[vi] = "nose"
            for li, (rx, rz, dep) in enumerate(((.0215, .0180, -.0012), (.0140, .0114, .0030), (.0105, .0085, .0170))):
                new = []
                for (ax, az) in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
                    # comma-shaped: outer end sits higher
                    p0 = A([o[0] + ax * rx * s, fy, o[2] + (az * rz + .005 * ax * sx) * s])
                    t = march(f, p0[None], A([[0, -1., 0]]), .4)[0]
                    new.append(self.v(p0 + A([0, -t + dep * s, 0]), f"nos{li}", False))
                self.nostril_ids += new
                self.bridge(prev, new, part="skin" if li < 2 else "nostril", flip=True); prev = new
            self.q(*prev[::-1], part="nostril")

    def drop_unused(self):
        """Remove tube vertices that sat inside a replaced patch."""
        used = np.zeros(len(self.p), bool); used[np.unique(self.f)] = True
        new = np.cumsum(used) - 1; m = lambda ids: [int(new[i]) for i in ids]
        self.p = self.p[used]; self.free = self.free[used]
        self.tag = [t for t, u in zip(self.tag, used) if u]; self.f = [tuple(m(a)) for a in self.f]
        self.T = np.where(used[self.T], new[self.T], -1); self.G = [m(r) for r in self.G]; self.B = [m(r) for r in self.B]
        self.leg_rings = {k: [m(l) for l in v] for k, v in self.leg_rings.items()}
        for d in (self.eye_loops, self.ear_loops):
            for v in d.values(): v["loops"] = [m(l) for l in v["loops"]]
        self.mouth_loops = [m(l) for l in self.mouth_loops]; self.nostril_ids = m(self.nostril_ids)

    def orient(self):
        """Give every face the same winding, pointing outward."""
        by = {}
        for i, a in enumerate(self.f):
            for j in range(4): by.setdefault(frozenset((a[j], a[(j + 1) % 4])), []).append(i)
        F = [tuple(a) for a in self.f]; seen = {0}; todo = [0]
        while todo:
            i = todo.pop(); a = F[i]
            for j in range(4):
                e = (a[j], a[(j + 1) % 4])
                for n in by[frozenset(e)]:
                    if n in seen: continue
                    b = F[n]
                    if any((b[m], b[(m + 1) % 4]) == e for m in range(4)): F[n] = b[::-1]
                    seen.add(n); todo.append(n)
        assert len(seen) == len(F), "mesh is not one connected piece"
        P = self.p; vol = sum(P[a[0]] @ np.cross(P[a[1]], P[a[2]]) + P[a[0]] @ np.cross(P[a[2]], P[a[3]]) for a in F)
        self.f = F if vol > 0 else [a[::-1] for a in F]

    def relax(self):
        n = len(self.p); E = set()
        for a in self.f:
            for i in range(4): E.add(tuple(sorted((a[i], a[(i + 1) % 4]))))
        E = np.array(sorted(E)); self.edges = E
        deg = np.zeros(n); np.add.at(deg, E[:, 0], 1); np.add.at(deg, E[:, 1], 1)
        mir = self.mir = self.mirror_map()
        free = self.free
        for it in range(60):
            acc = np.zeros_like(self.p)
            np.add.at(acc, E[:, 0], self.p[E[:, 1]]); np.add.at(acc, E[:, 1], self.p[E[:, 0]])
            avg = acc / deg[:, None]
            w = np.where(np.array(self.tag) == "leg", .12, .5)[:, None]
            q = self.p + (avg - self.p) * w
            q = np.where(free[:, None], q, self.p)
            q[free] = project(self.fall, q[free], 2)
            self.p = (q + q[mir] * A([-1, 1, 1])) / 2
        self.p[free] = project(self.fall, self.p[free], 5)

    def unfold(self):
        """Where neighbouring loops overlap, slide their vertices apart until every face looks outward."""
        P, tag = self.p, self.tag; on = np.array([f or t in ("lid0", "lip0", "ear0", "nose", "nos0") for f, t in zip(self.free, tag)])
        F = np.array([f for f in self.f if on[list(f)].all()]); T = np.concatenate([F[:, k] for k in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])]); E = self.edges
        for it in range(200):
            a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; n = np.cross(b - a, c - a); d = (n * gradient(self.fall, (a + b + c) / 3)).sum(1) / (np.linalg.norm(n, axis=1) + 1e-12)
            bad = d < .30
            if not bad.any(): break
            v = np.zeros(len(P), bool); v[T[bad]] = True; v |= v[self.mir]
            acc = np.zeros_like(P); k = np.zeros(len(P)); np.add.at(acc, E[:, 0], P[E[:, 1]]); np.add.at(acc, E[:, 1], P[E[:, 0]]); np.add.at(k, E.ravel(), 1)
            q = P.copy(); q[v] += .35 * (acc[v] / k[v, None] - P[v]); q[v] = project(self.fall, q[v], 3); P = (q + q[self.mir] * A([-1, 1, 1])) / 2
        self.p = P; self.folds_left = int(bad.sum())

    def mirror_map(self):
        """Pair each vertex with its mirror image, from the starting layout."""
        P = self.p; M = P * A([-1, 1, 1]); D = ((P[:, None] - M[None]) ** 2).sum(-1)
        m = D.argmin(1); err = np.sqrt(D[np.arange(len(P)), m]).max()
        assert (m[m] == np.arange(len(P))).all(), "mirror map is not one-to-one"
        self.mirror_err = err
        return m

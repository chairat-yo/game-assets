"""Small mesh toolkit. A mesh is M: verts, quads/tris (4th index -1), per-corner uv + colour, per-face material + crease angle."""
import numpy as np, math
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
MATS = []
def mid(n):
    if n not in MATS: MATS.append(n)
    return MATS.index(n)
def hexc(h): h = h.lstrip('#'); return np.array([int(h[i:i+2], 16) / 255 for i in (0, 2, 4)])
def col(c): return hexc(c) if isinstance(c, str) else np.array(c, float)
def mix(a, b, t): return col(a) * (1 - t) + col(b) * t
def nz(v, ax=-1): return v / np.maximum(np.linalg.norm(v, axis=ax, keepdims=True), 1e-12)
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

class M:
    def __init__(s, v=None, f=None, uv=None, c=None, m=None, a=None, nrm=None):
        s.v = np.zeros((0, 3)) if v is None else np.asarray(v, float)
        s.f = np.zeros((0, 4), int) if f is None else np.asarray(f, int)
        n = len(s.f)
        s.uv = np.zeros((n, 4, 2)) if uv is None else uv
        s.c = np.ones((n, 4, 3)) if c is None else c
        s.m = np.zeros(n, int) if m is None else m
        s.a = np.full(n, 40.) if a is None else a
        s.n = np.zeros((len(s.v), 3)) if nrm is None else nrm            # optional shading normals (0 = automatic)
    def copy(s): return M(s.v.copy(), s.f.copy(), s.uv.copy(), s.c.copy(), s.m.copy(), s.a.copy(), s.n.copy())
    def _v(s, v, A=None):
        r = s.copy(); r.v = v
        if len(r.n) != len(v): r.n = np.zeros((len(v), 3))
        if A is not None: r.n = nz(r.n @ np.asarray(A).T)
        return r
    def move(s, x=0, y=0, z=0): return s._v(s.v + np.array(x if np.ndim(x) else (x, y, z), float))
    def scale(s, x, y=None, z=None):
        k = np.array([x, x if y is None else y, x if z is None else z], float); r = s._v(s.v * k, np.diag(1 / k))
        return r.flip() if np.prod(k) < 0 else r
    def rot(s, ax, deg, o=(0, 0, 0)): return s._v((s.v - o) @ R(ax, deg).T + o, R(ax, deg))
    def mat3(s, A): return s._v(s.v @ np.asarray(A).T, A)
    def aim(s, d, up=(0, 0, 1)): return s.mat3(frame(d, up))          # local +Z -> d
    def flip(s):
        r = s.copy(); t = r.f[:, 3] < 0
        def fl(x): y = x[:, ::-1].copy(); y[t] = np.stack([x[t][:, 2], x[t][:, 1], x[t][:, 0], x[t][:, 3]], 1) if t.any() else y[t]; return y
        r.f, r.uv, r.c = fl(s.f), fl(s.uv), fl(s.c); return r
    def mirror(s, ax=0): k = [1, 1, 1]; k[ax] = -1; return s.scale(*k)
    def map(s, fn): return s._v(np.asarray(fn(s.v.copy())))
    def fp(s): i = np.where(s.f < 0, s.f[:, :1], s.f); return s.v[i]   # corner positions
    def tint(s, fn):                                                  # fn(P)->(n,) or (n,3) multiplier
        r = s.copy(); P = s.fp().reshape(-1, 3); k = np.asarray(fn(P)); k = k[:, None] if k.ndim == 1 else k
        r.c = r.c * (k * np.ones((len(P), 3))).reshape(r.c.shape); return r
    def paint(s, fn, colr):                                           # fn(P)->mask 0..1 towards colr
        r = s.copy(); k = np.clip(np.asarray(fn(s.fp().reshape(-1, 3)), float), 0, 1).reshape(len(s.f), 4, 1); r.c = r.c * (1 - k) + col(colr) * k; return r
    def grad(s, a, b, ax=2, lo=None, hi=None):                        # multiply colour from a to b along an axis
        z = s.v[:, ax]; lo = z.min() if lo is None else lo; hi = z.max() if hi is None else hi; A, B = col(a), col(b)
        return s.tint(lambda P: A + (B - A) * np.clip((P[:, ax:ax+1] - lo) / (hi - lo + 1e-9), 0, 1))
    def color(s, c): r = s.copy(); r.c[:] = col(c); return r
    def mat(s, n): r = s.copy(); r.m[:] = mid(n); return r
    def crease(s, a): r = s.copy(); r.a[:] = a; return r
    def uvs(s, su, sv=None, ou=0, ov=0): r = s.copy(); r.uv = r.uv * [su, su if sv is None else sv] + [ou, ov]; return r
    def swapuv(s): r = s.copy(); r.uv = r.uv[..., ::-1].copy(); return r
    def wob(s, amp, seed=0, f=6.): # low-frequency hand-made wobble
        q = np.random.default_rng(seed); k = q.normal(size=(3, 3)) * f; p = q.random((3, 3)) * 6.3
        return s.map(lambda v: v + amp * np.stack([np.sin(v @ k[i] + p[i, 0]) * np.cos(v @ np.roll(k[i], 1) * .7 + p[i, 1]) for i in range(3)], 1))
    def bend(s, ax, amt, along=2): # parabola offset
        def fn(v): z = v[:, along]; v[:, ax] += amt * (z / (np.abs(z).max() + 1e-9)) ** 2; return v
        return s.map(fn)
    def bb(s): return s.v.min(0), s.v.max(0)
    def ground(s): return s.move(0, 0, -s.v[:, 2].min())
    def __add__(s, o): return join([s, o])

def R(ax, deg):
    a = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[ax] if isinstance(ax, str) else ax
    a = nz(np.array(a, float)); t = math.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
def frame(d, up=(0, 0, 1)):
    z = nz(np.array(d, float)); u = np.array(up, float)
    if abs(z @ nz(u)) > .999: u = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0])
    x = nz(np.cross(u, z)); return np.stack([x, np.cross(z, x), z], 1)
def join(L):
    L = [x for x in L if x is not None and len(x.f)]
    if not L: return M()
    o = np.cumsum([0] + [len(x.v) for x in L[:-1]])
    return M(np.concatenate([x.v for x in L]), np.concatenate([np.where(x.f < 0, -1, x.f + k) for x, k in zip(L, o)]), *[np.concatenate([getattr(x, n) for x in L]) for n in ('uv', 'c', 'm', 'a', 'n')])
def vol(m): i = np.where(m.f < 0, m.f[:, [2]], m.f); P = m.v[i] - m.v.mean(0); return (np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 1], P[:, 2])) + np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 2], P[:, 3]))).sum()
def outward(m): return m.flip() if vol(m) < 0 else m
def islands(E, n):                                                            # vertex -> island id (min hooking + pointer jumping)
    L = np.arange(n)
    while True:
        a, b = L[E[:, 0]], L[E[:, 1]]; lo, hi = np.minimum(a, b), np.maximum(a, b); k = lo != hi
        if not k.any(): return np.unique(L, return_inverse=True)[1].ravel()
        np.minimum.at(L, hi[k], lo[k])
        while True:
            q = L[L]
            if (q == L).all(): break
            L = q
def unify(m):
    """Repair winding: inside every connected island neighbours agree, and closed islands face outward. Game engines cull back faces, Blender's preview does not, so a slip here stays invisible until export."""
    if not len(m.f): return m
    e = max(np.ptp(m.v, axis=0).max(), 1e-9); w = np.unique(np.round(m.v / e * 2e5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); nF = len(m.f); tri = m.f[:, 3] < 0; F = np.where(m.f < 0, m.f[:, [2]], m.f); W = w[F]; n = w.max() + 1
    A = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 3]], W[:, [3, 0]]]); fc = np.tile(np.arange(nF), 4); k = A[:, 0] != A[:, 1]; A, fc = A[k], fc[k]; q = islands(A, n)[W[:, 0]]; N = q.max() + 1
    key = np.minimum(A[:, 0], A[:, 1]) * n + np.maximum(A[:, 0], A[:, 1]); d = A[:, 0] < A[:, 1]; u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); inv = inv.ravel(); net = np.bincount(inv, np.where(d, 1, -1), len(u))
    two = cnt[inv] == 2; mixed = np.bincount(q[fc], two & (net[inv] != 0), N) > 0; closed = np.bincount(q[fc], cnt[inv] % 2 == 1, N) == 0
    def vols(fl):
        c = np.stack([np.bincount(q, m.v[F[:, 0], j], N) / np.maximum(np.bincount(q, minlength=N), 1) for j in range(3)], 1)[q]; P = m.v[F] - c[:, None]; v = (np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 1], P[:, 2])) + np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 2], P[:, 3]))) * np.where(fl, -1, 1); return np.bincount(q, v, N)
    fl = np.zeros(nF, bool)
    if mixed.any():
        sel = np.nonzero(two & mixed[q[fc]])[0]; sel = sel[np.argsort(inv[sel], kind='stable')]; a, b = sel[0::2], sel[1::2]; bad = net[inv[a]] != 0; G = {}
        for x, y, z in zip(fc[a].tolist(), fc[b].tolist(), bad.tolist()): G.setdefault(x, []).append((y, z)); G.setdefault(y, []).append((x, z))
        seen = np.zeros(nF, bool)
        for r in np.nonzero(mixed[q])[0].tolist():
            if seen[r]: continue
            seen[r] = True; st = [r]; comp = [r]
            while st:
                x = st.pop()
                for y, z in G.get(x, ()):
                    if not seen[y]: seen[y] = True; fl[y] = fl[x] ^ z; st.append(y); comp.append(y)
            comp = np.array(comp)
            if fl[comp].mean() > .5: fl[comp] = ~fl[comp]                       # keep what most faces already did
    if not mixed.any(): return m                                                # consistent islands keep the side they were drawn with (paper-thin leaves have no volume to judge by)
    fl = fl ^ (closed & mixed & (vols(fl) < 0))[q]
    if not fl.any(): return m
    r = m.copy(); g = M(m.v, m.f[fl], m.uv[fl], m.c[fl], m.m[fl], m.a[fl], m.n).flip(); r.f[fl], r.uv[fl], r.c[fl] = g.f, g.uv, g.c; return r
def catmull(P, n, closed=False):
    P = np.asarray(P, float); N = len(P); m = N if closed else N - 1; out = []
    g = (lambda i: P[i % N]) if closed else (lambda i: P[i] if 0 <= i < N else (2 * P[0] - P[1] if i < 0 else 2 * P[-1] - P[-2]))
    for i in range(m):
        a, b, c, d = g(i-1), g(i), g(i+1), g(i+2)
        for t in np.linspace(0, 1, n, endpoint=False): out.append(.5 * (2*b + (c-a)*t + (2*a-5*b+4*c-d)*t*t + (3*b-a-3*c+d)*t**3))
    if not closed: out.append(P[-1])
    return np.array(out)
def lens(P, closed=False):
    d = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]) if closed else P, axis=0), axis=1); return np.concatenate([[0], np.cumsum(d)])

def grid(P, cu=False, cv=False, c='#ffffff', mat='plain', U=None, V=None, a=40., cols=None, wld=True, crisp=False):
    """P[nu,nv,3]; u = rows, v = columns. U/V are uv coords per row/column (length +1 when closed). cols: (nu,3) or (nu,nv,3)."""
    nu, nv = P.shape[:2]; fu, fv = nu if cu else nu - 1, nv if cv else nv - 1
    i, j = np.meshgrid(np.arange(fu), np.arange(fv), indexing='ij'); i, j = i.ravel(), j.ravel()
    I = np.stack([i, i + 1, i + 1, i], 1); J = np.stack([j, j, j + 1, j + 1], 1)
    U = np.linspace(0, 1, fu + 1) if U is None else np.asarray(U); V = np.linspace(0, 1, fv + 1) if V is None else np.asarray(V)
    uv = np.stack([U[I], V[J]], -1); f = (I % nu) * nv + J % nv
    if cols is None: C = np.broadcast_to(col(c), (len(f), 4, 3)).copy()
    elif crisp: C = np.repeat(np.asarray(cols, float)[i][:, None], 4, 1).copy()
    else: cols = np.asarray(cols, float); C = (cols[I % nu] if cols.ndim == 2 else cols[I % nu, J % nv]).copy()
    return (weld if wld else (lambda x: x))(M(P.reshape(-1, 3), f, uv, C, np.full(len(f), mid(mat)), np.full(len(f), float(a))))
def weld(m, eps=1e-6):
    k = np.round(m.v / eps).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    f = np.where(m.f < 0, -1, inv[m.f]); uv, c = m.uv.copy(), m.c.copy(); keep = np.ones(len(f), bool)
    for q in range(len(f)):
        s = f[q]
        if s[3] < 0:
            if len({s[0], s[1], s[2]}) < 3: keep[q] = False
            continue
        for k0 in range(4):
            if s[k0] == s[(k0 + 1) % 4]:
                idx = [x for x in range(4) if x != k0]; t = s[idx]
                if len(set(t)) < 3: keep[q] = False
                f[q] = [*t, -1]; uv[q] = uv[q][idx + [idx[2]]]; c[q] = c[q][idx + [idx[2]]]; break
    return M(m.v[first], f[keep], uv[keep], c[keep], m.m[keep], m.a[keep], m.n[first])

def lathe(prof, n=24, c='#ffffff', mat='plain', uv=None, a=40., cols=None, sub=0, arc=360, crisp=False):
    """prof [(r,z)] bottom->top on the outside. uv=(repeats around, metres per repeat along). Texture U runs around."""
    P = np.asarray(prof, float)
    if sub:
        P0 = P; P = catmull(P0, sub); P[:, 0] = np.maximum(P[:, 0], 0)
        if cols is not None: cols = np.repeat(np.array([col(x) for x in cols]), sub, 0)[:len(P)]
    elif cols is not None: cols = np.array([col(x) for x in cols])
    full = arc == 360; t = np.radians(np.linspace(0, arc, n, endpoint=not full)); r, z = P[:, :1], P[:, 1:2]
    X = np.stack([r * np.cos(t), r * np.sin(t), z * np.ones_like(t)], -1); L = lens(P)
    ru, mv = uv or (1, .5)
    g = grid(X, cv=full, c=c, mat=mat, U=L / mv, V=np.linspace(0, ru, n + 1 if full else n), a=a, cols=cols, crisp=crisp); g.uv = g.uv[..., ::-1].copy()
    return g.flip()
def frames(P, closed=False, up=(0, 0, 1)):
    T = nz(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else nz(np.gradient(P, axis=0)); u = np.array(up, float)
    if abs(T[0] @ u) > .98: u = np.array([0, 1., 0]) if abs(T[0][1]) < .9 else np.array([1., 0, 0])
    N = [nz(u - (u @ T[0]) * T[0])]
    for k in range(1, len(P)):
        b = np.cross(T[k-1], T[k]); s = np.linalg.norm(b); n = N[-1]
        if s > 1e-9: n = R(b / s, math.degrees(math.atan2(s, T[k-1] @ T[k]))) @ n
        N.append(nz(n - (n @ T[k]) * T[k]))
    N = np.array(N)
    if closed:
        n = N[-1]; b = np.cross(T[-1], T[0]); s = np.linalg.norm(b)
        if s > 1e-9: n = R(b / s, math.degrees(math.atan2(s, T[-1] @ T[0]))) @ n
        e = math.atan2(np.cross(n, N[0]) @ T[0], n @ N[0]); L = lens(P, True)[:-1] / lens(P, True)[-1]
        N = np.array([R(T[k], math.degrees(e * L[k])) @ N[k] for k in range(len(P))])
    return T, N, np.cross(T, N)
def tube(path, r, n=10, c='#ffffff', mat='plain', sub=0, closed=False, caps='round', uv=None, a=40., up=(0, 0, 1), flat=1., twist=0, cols=None, prof=None):
    """Swept tube. r scalar / per-point / fn(t). Texture U runs along the tube. prof: optional (k,2) cross-section (unit)."""
    P = np.asarray(path, float); P = catmull(P, sub, closed) if sub else P
    T, N, B = frames(P, closed, up); L = lens(P, closed); t = L[:len(P)] / L[-1]
    rr = np.array([r(x) for x in t], float) if callable(r) else np.interp(t, np.linspace(0, 1, len(r)), r) if np.ndim(r) else np.full(len(P), float(r))
    if caps == 'round' and not closed:
        q = [1, .92, .7, .38]; e0 = [(P[0] - T[0] * rr[0] * s, rr[0] * k, 0) for s, k in ((1, 0), (q[1], .39), (q[2], .714), (q[3], .925))]; e1 = [(P[-1] + T[-1] * rr[-1] * s, rr[-1] * k, -1) for s, k in ((q[3], .925), (q[2], .714), (q[1], .39), (1, 0))]
        ix = [0] * 4 + list(range(len(P))) + [len(P) - 1] * 4
        P = np.concatenate([[x[0] for x in e0], P, [x[0] for x in e1]]); rr = np.concatenate([[x[1] for x in e0], rr, [x[1] for x in e1]]); T, N, B = T[ix], N[ix], B[ix]; t = t[ix]; L = L[ix]
        if cols is not None: cols = np.asarray(cols)[ix]
    elif caps == 'flat' and not closed:
        ix = [0] + list(range(len(P))) + [len(P) - 1]; P, rr, T, N, B, t, L = P[ix], rr[ix], T[ix], N[ix], B[ix], t[ix], L[ix]; rr[0] = rr[-1] = 0
        if cols is not None: cols = np.asarray(cols)[ix]
    if prof is None: h = np.arange(n) / n * 2 * np.pi; prof = np.stack([np.cos(h), np.sin(h) * flat], 1)
    prof = np.asarray(prof, float); n = len(prof); w = np.radians(twist) * t
    x = prof[None, :, 0] * np.cos(w)[:, None] - prof[None, :, 1] * np.sin(w)[:, None]; y = prof[None, :, 0] * np.sin(w)[:, None] + prof[None, :, 1] * np.cos(w)[:, None]
    X = P[:, None] + rr[:, None, None] * (x[..., None] * N[:, None] + y[..., None] * B[:, None])
    mu, rv = uv or (.4, 1); return outward(grid(X, cu=closed, cv=True, c=c, mat=mat, U=L / mu, V=np.linspace(0, rv, n + 1), a=a, cols=cols))
def rope(path, r, c='#e8c98a', c2=None, sub=0, pitch=6., n=6, closed=False, strands=3, mat='rope'):
    """Laid rope: twisted strands around a path."""
    P = np.asarray(path, float); P = catmull(P, sub, closed) if sub else P; L = lens(P, closed); tot = L[-1]
    k = max(8, int(tot / (r * pitch) * 5)); s = np.linspace(0, tot, k, endpoint=not closed); Pc = np.concatenate([P, P[:1]]) if closed else P
    Q = np.stack([np.interp(s, L, Pc[:, i]) for i in range(3)], 1); T, N, B = frames(Q, closed); turns = tot / (r * pitch)
    if closed: turns = max(1, round(turns))
    out = []
    for q in range(strands):
        h = 2 * np.pi * (s / tot * turns + q / strands); C = Q + r * .52 * (np.cos(h)[:, None] * N + np.sin(h)[:, None] * B)
        out.append(tube(C, r * .56, n, c if q or not c2 else c2, mat, closed=closed, uv=(r * 6, 1)))
    return join(out)
def ribbon(path, w, up=(0, 0, 1), th=.004, c='#ffffff', mat='plain', sub=0, k=5, fold=0., cup=0., uv=None, cols=None, a=50., side=None, tipr=None):
    """Closed thin strip (leaf, cloth). w scalar/list/fn(t) = full width; fold>0 = V fold; cup curves edges up. V across, U along."""
    P = np.asarray(path, float); P = catmull(P, sub) if sub else P; L = lens(P); t = L / L[-1]; T = nz(np.gradient(P, axis=0))
    W = np.array([w(x) for x in t]) if callable(w) else np.interp(t, np.linspace(0, 1, len(w)), w) if np.ndim(w) else np.full(len(P), float(w))
    if side is None: _, N, B = frames(P, up=up); S = B
    else: S = np.asarray(side, float) * np.ones((len(P), 1)); S = nz(S - (S * T).sum(1)[:, None] * T); N = np.cross(S, T)
    x = np.linspace(-1, 1, k); h = np.abs(x) * fold + x * x * cup
    top = P[:, None] + (x[None, :, None] * S[:, None] + h[None, :, None] * N[:, None]) * (W / 2)[:, None, None]
    thk = np.minimum(th, W * .5)[:, None, None] * (1 - .55 * np.abs(x) ** 3)[None, :, None]
    X = np.concatenate([top + N[:, None] * thk / 2, (top - N[:, None] * thk / 2)[:, ::-1]], 1)
    mu = uv or .5; V = np.concatenate([(x + 1) / 2, (x[::-1] + 1) / 2, [0]])
    g = grid(X, cv=True, c=c, mat=mat, U=L / mu, V=V, a=a, cols=cols).flip()
    return join([g, _cap(X[0], g, 0, c if cols is None else cols[0], mat), _cap(X[-1][::-1], g, 1, c if cols is None else cols[-1], mat)]) if W[0] > 1e-4 or W[-1] > 1e-4 else g
def _cap(ring, g, u, c, mat):
    n = len(ring); k = n // 2; f = [(i, i + 1, n - 2 - i, n - 1 - i) for i in range(k - 1)]
    return weld(M(ring, f, np.full((len(f), 4, 2), .5), np.broadcast_to(col(c), (len(f), 4, 3)).copy(), np.full(len(f), mid(mat)), np.full(len(f), 30.)))
def box(x, y, z, b=.01, c='#ffffff', mat='plain', seg=2, uv=.5, grain=None, a=40., div=0):
    """Rounded box centred on origin. Texture U runs along the longest side."""
    h = np.array([x, y, z]) / 2; b = min(b, h.min() * .98); q = np.sin(np.linspace(0, 1, seg + 1) * np.pi / 4) / math.sin(math.pi / 4) * b if seg else np.array([0.])
    q = np.tan(np.linspace(0, 1, seg + 1) * np.pi / 4) * b
    def axis(H):
        lo = -H + b - q[::-1]; m = np.linspace(-H + b, H - b, div + 2)[1:-1] if div else []; return np.unique(np.round(np.concatenate([lo, m, -lo]), 9))
    A = [axis(H) for H in h]; g = np.argmax(h) if grain is None else grain; out = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for sg in (-1, 1):
            X = np.zeros((len(A[u]), len(A[w]), 3)); X[..., u] = A[u][:, None]; X[..., w] = A[w][None]; X[..., ax] = sg * h[ax]
            o = [u, w] if (u == g or (ax == g)) else [w, u]; UV = np.stack([X[..., o[0]], X[..., o[1]]], -1) / uv + (ax * .37 + sg * .11)
            I = np.clip(X, -(h - b), h - b); D = X - I; X2 = I + nz(D) * b if b > 0 else X
            gm = grid(X2, c=c, mat=mat, a=a); nu, nv = X.shape[:2]; i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij'); i, j = i.ravel(), j.ravel()
            IJ = np.stack([np.stack([i, j], 1), np.stack([i+1, j], 1), np.stack([i+1, j+1], 1), np.stack([i, j+1], 1)], 1)
            if len(gm.f) == len(IJ): gm.uv = UV[IJ[..., 0], IJ[..., 1]]
            out.append(gm if sg > 0 else gm.flip())
    return weld(join(out), 1e-7)
def inset(P, d):
    a = np.roll(P, 1, 0); b = np.roll(P, -1, 0); e1, e2 = nz(P - a), nz(b - P); n1, n2 = np.stack([-e1[:, 1], e1[:, 0]], 1), np.stack([-e2[:, 1], e2[:, 0]], 1)
    m = nz(n1 + n2); return P + m * (d / np.maximum((m * n1).sum(1), .35))[:, None]
def prism(outline, h, b=.004, c='#ffffff', side=None, mat='plain', uv=.5, seg=2, a=40., smat=None, holes=()):
    """Extruded, bevelled outline (counter-clockwise xy), z from -h/2 to h/2."""
    P = np.asarray(outline, float)
    if (P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]).sum() < 0: P = P[::-1]
    an = np.linspace(0, np.pi / 2, seg + 1) if b > 0 else np.array([0.]); rings = []
    prof = [(b * (1 - math.sin(t)), -h/2 + b * (1 - math.cos(t))) for t in an] if b > 0 else [(0, -h/2)]
    prof = prof + [(d, -z) for d, z in prof[::-1]]
    for d, z in prof: q = inset(P, d) if d > 1e-9 else P; rings.append(np.concatenate([q, np.full((len(q), 1), z)], 1))
    X = np.array(rings); L = lens(P, True)
    s = grid(X, cv=True, c=side or c, mat=smat or mat, U=[z / uv for _, z in prof], V=L / uv, a=a).flip(); s.uv = s.uv[..., ::-1].copy()
    def cap(q, sg):
        tri = tessellate_polygon([[Vector((x, y, 0)) for x, y in q[:, :2]]]); f = []
        for t in tri:
            A = q[list(t), :2]; cr = (A[1, 0]-A[0, 0])*(A[2, 1]-A[0, 1])-(A[1, 1]-A[0, 1])*(A[2, 0]-A[0, 0]); f.append(list(t if (cr > 0) == (sg > 0) else t[::-1]) + [-1])
        f = np.array(f); return M(q, f, q[np.where(f < 0, f[:, :1], f)][..., :2] / uv, np.broadcast_to(col(c), (len(f), 4, 3)).copy(), np.full(len(f), mid(mat)), np.full(len(f), float(a)))
    return weld(join([s, cap(X[-1], 1), cap(X[0], -1)]))
def sphere(r=1, n=20, m=None, c='#ffffff', mat='plain', uv=(1, 1), a=60.):
    m = m or n // 2; t = np.linspace(0, np.pi, m + 1); return lathe([(r * math.sin(x), -r * math.cos(x)) for x in t], n, c, mat, (uv[0], np.pi * r / uv[1]), a)
def ell(x, y, z, n=20, **k): return sphere(1, n, **k).scale(x, y, z)
def torus(Rr, r, n=32, m=10, c='#ffffff', mat='plain', uv=None, a=60.): h = np.arange(n) / n * 2 * np.pi; return tube(np.stack([Rr * np.cos(h), Rr * np.sin(h), 0 * h], 1), r, m, c, mat, closed=True, uv=uv, a=a)
def cyl(r, h, n=20, b=None, c='#ffffff', mat='plain', uv=(1, .5), r2=None, top=None, a=40.):
    """Cylinder z 0..h with bevelled rims."""
    r2 = r if r2 is None else r2; b = min(r, h) * .12 if b is None else b
    P = [(0, 0), (r - b, 0), (r - b * .3, b * .3), (r, b), (r2, h - b), (r2 - b * .3, h - b * .3), (r2 - b, h), (0, h)]
    m = lathe(P, n, c, mat, uv, a)
    if top:
        q = m.fp()[:, :, 2].min(1) > h - 1e-6; m.m[q] = mid(top); m.uv[q] = m.fp()[q][..., :2] / (2.1 * max(r2, 1e-6)) + .5
    return m
def ico(sub=2):
    p = (1 + 5 ** .5) / 2; v = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    f = [(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    v = [tuple(x) for x in nz(np.array(v, float))]
    for _ in range(sub):
        mc = {}; nf = []
        def md(a, b):
            k = (min(a, b), max(a, b))
            if k not in mc: v.append(tuple(nz((np.array(v[a]) + v[b]) / 2))); mc[k] = len(v) - 1
            return mc[k]
        for a, b, c_ in f: x, y, z = md(a, b), md(b, c_), md(c_, a); nf += [(a, x, z), (b, y, x), (c_, z, y), (x, y, z)]
        f = nf
    return np.array(v), np.array([(*t, -1) for t in f])
def blob(r=1, sub=2, c='#ffffff', mat='plain', seed=0, amp=.12, f=2.2, uv=1.):
    v, F0 = ico(sub); q = np.random.default_rng(seed); K = q.normal(size=(5, 3)) * f; p = q.random(5) * 6.3; v2 = v * (1 + amp * np.sin(v @ K.T + p).mean(1)[:, None] * 2)
    P = v2[np.where(F0 < 0, F0[:, :1], F0)]; uvp = np.stack([P[..., 0] + P[..., 1] * .5, P[..., 2] + P[..., 1] * .5], -1) / uv
    return M(v2 * r, F0, uvp * r, np.broadcast_to(col(c), (len(F0), 4, 3)).copy(), np.full(len(F0), mid(mat)), np.full(len(F0), 70.))
def knot(r, c, mat='plain', seed=0): # simple overhand-looking knot
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False); P = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1) * r * .42
    return tube(P, r * .5, 8, c, mat, closed=True)
def circle(r, n=32, z=0, a0=0): h = np.arange(n) / n * 2 * np.pi + a0; return np.stack([r * np.cos(h), r * np.sin(h), np.full(n, z)], 1)

# ---- instancing, shells, beams -------------------------------------------------------------------------------------
def inst(P, pos, d, up, s, c0=None, c1=None, N=None):
    """Copy proto P (leaf axis +Y, face +Z, unit length) to k places. s (k,) or (k,3); colours run c0 (base) -> c1 (tip); N (k,3) shading normals."""
    pos = np.asarray(pos, float); k = len(pos); Y = nz(np.asarray(d, float) * np.ones((k, 3))); X = nz(np.cross(Y, np.asarray(up, float) * np.ones((k, 3)))); Z = np.cross(X, Y); s = np.asarray(s, float) * np.ones(k) if np.ndim(s) < 2 else np.asarray(s, float); s = np.repeat(s[:, None], 3, 1) if s.ndim == 1 else s
    v = pos[:, None] + sum((P.v[None, :, i:i+1] * s[:, None, i:i+1]) * A[:, None] for i, A in enumerate((X, Y, Z))); n = len(P.v); F = np.where(P.f < 0, -1, P.f)[None] + (np.arange(k) * n)[:, None, None] * (P.f >= 0)[None]
    C = np.repeat(P.c[None], k, 0)
    if c0 is not None:
        c0 = np.asarray(c0, float) * np.ones((k, 3)); c1 = c0 if c1 is None else np.asarray(c1, float) * np.ones((k, 3)); t = np.clip(P.fp()[..., 1], 0, 1)[None, ..., None]; C = C * (c0[:, None, None] * (1 - t) + c1[:, None, None] * t)
    return M(v.reshape(-1, 3), F.reshape(-1, 4), np.repeat(P.uv[None], k, 0).reshape(-1, 4, 2), C.reshape(-1, 4, 3), np.tile(P.m, k), np.tile(P.a, k), np.zeros((k * n, 3)) if N is None else np.repeat(np.asarray(N, float), n, 0))
def leafp(w=.42, h=.10, droop=.12, mat='leafplain', at=.42):          # closed 8-triangle leaf
    v = np.array([(0, 0, 0), (w / 2, at, -h * .25), (0, 1, -droop), (-w / 2, at, -h * .25), (0, at, h * .6)]); f = np.array([(0, 1, 2, 4), (0, 4, 2, 3), (0, 3, 1, -1), (3, 2, 1, -1)]); i = np.where(f < 0, f[:, [2]], f); return M(v, f, np.stack([v[i][..., 0] / w + .5, v[i][..., 1]], -1), None, np.full(4, mid(mat)), np.full(4, 180.))
def shell(P, th, c='#ffffff', mat='plain', uv=.5, a=40., side=None):  # closed slab from a grid of points (thickness along -normal)
    P = np.asarray(P, float); du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1); N = nz(np.cross(du, dv)); Q = P - N * th; X = np.concatenate([P, Q[:, ::-1]], 1); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1))]); W = lens(np.concatenate([X[0]]), True)
    g = grid(X, cv=True, c=c, mat=mat, U=L / uv, V=W / uv, a=a); nv = P.shape[1]
    e = [grid(np.stack([P[k], Q[k]]), c=side or c, mat=mat, U=[0, th / uv], V=lens(P[k]) / uv, a=a) for k in (0, -1)]
    m = weld(join([g, e[0], e[1].flip()]), 1e-6); return outward(m)
def beam(a, b, w, h=None, c='#ffffff', mat='wood', bev=.006, up=(0, 0, 1), uv=.5, div=0):
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); return box(w, h or w, L, bev, c, mat, 1, uv, 2, div=div).aim(b - a, up).move(*((a + b) / 2))

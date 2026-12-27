"""Hand-painted look, evaluated straight on the 3D surface so there are no seams."""
import bpy, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from shapes import *
from model import PARTS, EYE_UV

hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255
PALETTE = {
    "capy_adult": dict(base="A97045", light="E0AE74", dark="6F472D", nose="51423D", sock="4C3830", ear="A8786A", blush="D9734F", iris="6B3A1C"),
    "capy_pup": dict(base="C39768", light="EDC792", dark="96704D", nose="66544D", sock="6B4E40", ear="CF9A88", blush="EC8662", iris="74421F"),
    "capy_chonk": dict(base="7C4C33", light="B27C50", dark="533628", nose="443734", sock="3E2D28", ear="96685C", blush="C76A4C", iris="5E3218"),
}
_t = np.random.default_rng(7).random((64, 64, 64), dtype=np.float32).ravel()


def noise(p):
    i = np.floor(p).astype(np.int32); f = (p - i).astype(np.float32); f = f * f * (3 - 2 * f); out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                out = out + w * _t[((i[:, 0] + a) & 63) * 4096 + ((i[:, 1] + b) & 63) * 64 + ((i[:, 2] + c) & 63)]
    return out


def par(fn, *arrays, n=5):
    """Run fn over slices of large arrays on a few threads."""
    parts = [np.array_split(a, n * 3) for a in arrays]
    with ThreadPoolExecutor(n) as ex: return np.concatenate(list(ex.map(fn, *parts)))


step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * np.asarray(t)[:, None]


def raster(me, size):
    """Per-texel position, normal, tangent frame, part and lid amount."""
    me.calc_loop_triangles(); me.calc_tangents(); nt = len(me.loop_triangles); nl = len(me.loops)
    g = lambda c, a, n, k, d=np.float32: (lambda b: (c.foreach_get(a, b), b.reshape(-1, k) if k > 1 else b)[1])(np.zeros(n * k, d))
    tl = g(me.loop_triangles, "loops", nt, 3, np.int32); tp = g(me.loop_triangles, "polygon_index", nt, 1, np.int32)
    uv = g(me.uv_layers[0].data, "uv", nl, 2); vi = g(me.loops, "vertex_index", nl, 1, np.int32); co = g(me.vertices, "co", len(me.vertices), 3)
    nr, tg, bs = g(me.loops, "normal", nl, 3), g(me.loops, "tangent", nl, 3), g(me.loops, "bitangent_sign", nl, 1)
    lid = g(me.attributes["lid"].data, "value", len(me.vertices), 1); lip = g(me.attributes["lip"].data, "value", len(me.vertices), 1); part = g(me.attributes["part"].data, "value", len(me.polygons), 1, np.int32)
    ids, tri, bar = [], [], []; q = uv * size - .5
    for t in range(nt):
        a, b, c = q[tl[t]]; x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); X = X.ravel(); Y = Y.ravel()
        u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / d; v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / d
        ok = (u >= -.002) & (v >= -.002) & (u + v <= 1.002) & (X >= 0) & (Y >= 0) & (X < size) & (Y < size)
        ids.append(Y[ok] * size + X[ok]); tri.append(np.full(ok.sum(), t)); bar.append(np.stack([1 - u[ok] - v[ok], u[ok], v[ok]], 1))
    keep = part[tp[np.concatenate(tri)]] != PARTS.index("tuft"); ids, tri, bar = np.concatenate(ids)[keep], np.concatenate(tri)[keep], np.concatenate(bar)[keep]
    ids, k = np.unique(ids, return_index=True); tri = tri[k]; bar = bar[k].astype(np.float32)
    L = tl[tri]; I = lambda arr: (arr[L] * bar[..., None]).sum(1); u = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    N, T = u(I(nr)), u(I(tg)); B = np.cross(N, T) * bs[L[:, 0]][:, None]
    return dict(id=ids, P=I(co[vi]), N=N, T=T, B=B, part=part[tp[tri]], lid=(lid[vi][L] * bar).sum(1), lip=(lip[vi][L] * bar).sum(1), uv=I(uv), size=size)


def spread(img, ids, size, n=14):
    """Bleed colour past island borders so mipmaps stay clean."""
    have = np.zeros(size * size, bool); have[ids] = True; have = have.reshape(size, size); img = img.reshape(size, size, -1)
    for _ in range(n):
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            h2 = np.roll(have, sh, ax); m = h2 & ~have
            img[m] = np.roll(img, sh, ax)[m]; have = have | m
    return img


def fur(C, p):
    """Clumped fur strokes that flow from the nose back and down the legs."""
    s = scale_of(C); q = p / s; leg = step(.17, .08, q[:, 2]); f = 0
    for fr, am, off in ((34, 1.0, 0), (78, .45, 9.3)):
        warp = noise(q * 7 + off) * 1.6
        hd = step(C["neck"][0][1] / s + .02, C["skull"][0][1] / s, q[:, 1]); dy = .72 + .22 * hd; dz = np.sqrt(1 - dy * dy)
        along, across = q[:, 1] * dy - q[:, 2] * dz, q[:, 1] * dz + q[:, 2] * dy          # hair runs back and down
        body = noise(np.stack([q[:, 0] * fr + warp, along * fr * .15, across * fr + warp], 1) + off)
        # on the head, hair fans out from the nose
        tip = q - A([0, (C["muzzle"][0][1] - C["muzzle"][1][1]) / s + .05, C["nostril"][1] / s]); rad = np.linalg.norm(tip, axis=1) + 1e-6; dr = tip / rad[:, None] * fr * .24
        face = noise(np.concatenate([dr + warp[:, None] * .5, ], 1) + np.stack([rad * fr * .16] * 3, 1) * A([.2, .9, .3]) + off)
        a = body * (1 - hd) + face * hd
        b = noise(np.stack([q[:, 0] * fr, q[:, 1] * fr, q[:, 2] * fr * .18], 1) + off)
        f = f + am * (a * (1 - leg) + b * leg)
    f = f / 1.45; return .5 + (f - .5) * 1.35


def masks(C, p):
    s = scale_of(C); mz, mh, _ = C["muzzle"]; fy = mz[1] - mh[1]; nx, nz = C["nostril"]; q = np.abs(p[:, 0])
    pad = np.sqrt((p[:, 0] / (.088 * s)) ** 2 + ((p[:, 1] - fy) / (.080 * s)) ** 2 + ((p[:, 2] - nz + .020 * s) / (.068 * s)) ** 2)
    phil = np.exp(-(p[:, 0] / (.0060 * s)) ** 2) * step(fy + .06 * s, fy + .03 * s, p[:, 1]) * step(nz + .012 * s, nz - .02 * s, p[:, 2]) * step(C["mouth_z"] + .010 * s, C["mouth_z"] + .075 * s, p[:, 2])
    return pad, phil


def warm(k):
    """Shade towards warm brown instead of grey-green."""
    return k[:, None] ** A([.75, 1.05, 1.35], np.float32)


def height(C, p, skin):
    s = scale_of(C); pad, phil = masks(C, p); furry = step(.75, 1.25, pad) * skin
    leather = noise(p / s * 210) * (1 - step(.7, 1.1, pad)) * skin
    return s * (.0032 * fur(C, p) * furry + .0005 * leather - 0.0022 * phil * skin)


def paint(C, name, me, out, size=int(os.environ.get("TEX", 2048))):
    R = raster(me, size); P, N, part, lid = R["P"].astype(np.float32), R["N"], R["part"], R["lid"]; s = scale_of(C); n = len(P)
    pal = {k: hexc(v) for k, v in PALETTE[name].items()}; is_ = lambda x: part == PARTS.index(x)
    skin = is_("skin").astype(np.float32); inner, mouth, nos, eye, tooth, tongue, nail = (is_(x) for x in PARTS[2:3] + ["mouth", "nostril", "eye", "tooth", "tongue", "nail"])
    q = P / s; body_z = np.interp(-P[:, 1], [-C["rump"][0][1], -C["chest"][0][1], -C["skull"][0][1]], [C["rump"][0][2], C["chest"][0][2], C["skull"][0][2] - .03 * s])
    h = (P[:, 2] - body_z) / C["mid"][1]; F = par(lambda x: fur(C, x), P); lo = noise(q * 5 + 3)
    pad, phil = masks(C, P); mz, mh, _ = C["muzzle"]
    # ---- coat: light underside, warm sides, darker saddle, dark muzzle and socks
    col = np.tile(pal["base"], (n, 1))
    col = mix(col, pal["light"], step(-.15, -.95, h + (lo - .5) * .22) * .58)
    col = mix(col, pal["dark"], step(.35, 1.05, h * .7 + N[:, 2] * .35 + (lo - .5) * .30) * .60)
    front = step(C["eye"][0][1] - .02 * s, mz[1] - mh[1] + .05 * s, P[:, 1])
    jawl = step(C["mouth_z"] + .012 * s, C["mouth_z"] - .02 * s, P[:, 2]) * step(C["skull"][0][1], C["skull"][0][1] - .10 * s, P[:, 1])
    col = mix(col, pal["light"], jawl * .30)
    col = mix(col, pal["dark"], front * .45)
    col = mix(col, pal["sock"], step(C["front"][2] / s * .72, C["front"][2] / s * .30, q[:, 2] + (F - .5) * .035) * .94)
    for sx in (1, -1):
        c = A(C["cheek"][0]) * A([sx, 1, 1]) + A([C["cheek"][1] * .72 * sx, -.02 * s, .010 * s])
        d = np.linalg.norm((P - c) / A([.07, .062, .044]) / s, axis=1); col = mix(col, pal["blush"], np.exp(-d * d * 1.3) * .26)
        e = A(C["eye"][0]) * A([sx, 1, 1]); d = np.linalg.norm(P - e, axis=1) / C["eye"][1]
        col = mix(col, pal["light"], np.exp(-((d - 1.55) / .62) ** 2) * .50 * (1 - lid))
    # painted strokes: two soft tones plus a few crisp light hairs
    hd_ = step(C["neck"][0][1], C["skull"][0][1], P[:, 1]); w = step(.75, 1.25, pad) * (1 - .25 * step(-.25, -.80, h))
    col *= warm(1 + (F - .5) * .36 * w * (1 - .72 * hd_)); col = mix(col, pal["light"], step(.60, .95, F) * .16 * w * (1 - .85 * hd_))
    col = mix(col, pal["nose"], (1 - step(.62, 1.55, pad + (F - .5) * .16)) * .90)
    col = mix(col, pal["nose"] * .75, phil * .45); col = mix(col, pal["nose"] * .62, step(.70, .92, lid) * .95)
    holes = nos * 0.
    for sx in (1, -1):
        u = (P[:, 0] * sx - C["nostril"][0]) / s; d = np.hypot(u / .0185, ((P[:, 2] - C["nostril"][1]) / s - .30 * u) / .0150); near = P[:, 1] < mz[1] - mh[1] + .06 * s
        hole = (1 - step(.86, 1.12, d)) * near * (skin + nos); col = mix(col, pal["nose"] * .20, hole); holes = holes + hole
    rough = np.where(skin > 0, .82 - .34 * (1 - step(.72, 1.12, pad)), .5); ao = np.ones(n)
    f = lambda x: par(lambda y: surface(C, y), x); Pd = P.astype(np.float64)
    for hh, k in ((.012, .55), (.03, .45), (.07, .38), (.14, .26)):
        ao -= k * np.clip((hh * s - f(Pd + N * hh * s)) / (hh * s), 0, 1) * .5
    ao = np.where(skin > 0, np.clip(ao, .25, 1), 1); groundao = step(-.02, .10, q[:, 2]) * .25 + .75; ao = np.where((N[:, 2] < -.5) & (skin > 0), ao * groundao, ao)
    # short, fine hairs over the face so the head belongs to the same coat
    rn = P / s - A([0, (mz[1] - mh[1]) / s + .05, C["nostril"][1] / s]); rr = np.linalg.norm(rn, axis=1) + 1e-6; dv = rn / rr[:, None]
    hair = par(lambda a, b: noise(np.concatenate([a * 34 + b[:, None] * A([2.2, 6.5, 3.1]), ], 1)) * .6 + noise(a * 71 + b[:, None] * A([5.0, 11.0, 7.0]) + 5) * .4, dv.astype(np.float32), rr.astype(np.float32))
    hw = step(C["neck"][0][1] + .04 * s, C["skull"][0][1] + .02 * s, P[:, 1]) * step(.75, 1.4, pad) * skin * (1 - step(.3, .7, lid)); col *= warm(1 + (hair - .5) * .34 * hw)
    lipc = step(.25, .85, R["lip"]); col = np.where(((skin > 0) | mouth)[:, None], mix(col, np.tile(pal["nose"] * .52, (n, 1)), lipc * .95), col)
    # ---- small pieces
    if inner.any():
        depth = np.ones(n)
        for sx in (1, -1):
            b = A(C["ear"][0]) * A([sx, 1, 1]); u = A([.42 * sx, .2, 1]) / np.linalg.norm([.42, .2, 1]); d = (P - b) @ u / C["ear"][2]; depth = np.where(P[:, 0] * sx > 0, d, depth)
        t = step(.35, .95, depth); col[inner] = (pal["ear"] * .62 + (pal["ear"] * 1.08 - pal["ear"] * .62) * t[:, None])[inner]; ao[inner] = (.55 + .45 * t)[inner]; rough[inner] = .7
    dep = np.clip((P[:, 1] - (mz[1] - mh[1])) / (.11 * s), 0, 1)
    col[mouth] = (hexc("B4524A") * (1 - .72 * dep[:, None]))[mouth] * (1 - lipc[mouth])[:, None] + pal["nose"] * .45 * lipc[mouth][:, None]; rough[mouth] = .38; ao[mouth] = (1 - .7 * dep)[mouth]
    col[nos] = pal["nose"] * .20; rough = rough + (.95 - rough) * np.clip(holes, 0, 1); rough[nos] = .95; ao = np.where(holes > .5, np.minimum(ao, .5), ao); ao[nos] = .4
    # tile-local coordinates for eyes, tongue, teeth and nails
    for prt, m in (("eye", eye), ("tongue", tongue), ("tooth", tooth), ("nail", nail), ("toe", part == PARTS.index("toe"))):
        u = R["uv"][m]; t = TILE[prt]; ax, ay = t[1] - t[0], t[3] - t[0]; d = u - t[0]; x = d @ ax / (ax @ ax) - .5; y = d @ ay / (ay @ ay) - .5
        if prt == "eye":
            r = (np.hypot(x, y) / .485) ** (1 / EYE_UV) * 133; an = np.arctan2(y, x)     # degrees away from the gaze direction
            c = np.tile(hexc("120A07"), (m.sum(), 1)); glow = step(12, 40, r) * step(58, 44, r) * np.clip(.5 - .62 * np.sin(an), 0, 1)
            c = mix(c, pal["iris"], glow); c = mix(c, hexc("C98B4E"), glow ** 3 * .5); c = mix(c, hexc("2A1710"), step(47, 51, r)); c = mix(c, hexc("D8C3AE"), step(56, 60, r))
            for deg, pol, rad, amt in ((128, 25, 12.5, 1), (-48, 27, 5.5, .85)):
                a, b = np.radians(r), np.radians(pol); dd = np.degrees(np.arccos(np.clip(np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b) * np.cos(an - np.radians(deg)), -1, 1)))
                c = mix(c, hexc("FFFDF6"), (1 - step(rad * .86, rad, dd)) * amt)
            col[m] = c; rough[m] = .07
        elif prt == "tongue": col[m] = mix(np.tile(hexc("D9796F"), (m.sum(), 1)), hexc("A84C48"), np.exp(-(x / .02) ** 2) * .5); rough[m] = .35; ao[m] = .85
        elif prt == "tooth": col[m] = hexc("F2DFB4"); rough[m] = .3; ao[m] = .9
        elif prt == "toe": r = np.hypot(x, y) * 2; col[m] = mix(np.tile(pal["sock"] * 1.10, (m.sum(), 1)), pal["sock"] * .72, step(.45, .95, r)); rough[m] = .8; ao[m] = 1 - .35 * step(.5, 1, r)
        else: r = np.hypot(x, y) * 2; col[m] = mix(np.tile(hexc("82705F"), (m.sum(), 1)), hexc("4A3A32"), step(.2, .9, r)); rough[m] = .38
    # ---- small relief, taken from a 3D height field so islands always agree
    e = 4e-4 * s; g = np.zeros((n, 3), np.float32); furm = skin * (1 - step(.35, .8, lid))
    on = np.where(furm > 0)[0]; Pf, ff = P[on], furm[on]
    for i in range(3):
        o = np.zeros(3, np.float32); o[i] = e
        g[on, i] = par(lambda x, m: (height(C, x + o, m) - height(C, x - o, m)) / (2 * e), Pf, ff)
    nx, ny = -(g * R["T"]).sum(1), -(g * R["B"]).sum(1); nz = 1 / np.sqrt(1 + nx * nx + ny * ny)
    nrm = np.stack([nx * nz, ny * nz, nz], 1) * .5 + .5
    def save(tag, data, bg, colour):
        a = np.tile(np.asarray(bg, np.float32), (size * size, 1)); a[R["id"]] = np.clip(data, 0, 1); a = spread(a, R["id"], size)
        im = bpy.data.images.new(f"{name}_{tag}", size, size, alpha=False); im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        im.pixels.foreach_set(np.concatenate([a, np.ones((size, size, 1), np.float32)], 2).ravel().astype(np.float32))
        im.filepath_raw = os.path.join(out, f"{name}_{tag}.png"); im.file_format = "PNG"; im.save(); return im
    use = len(R["id"]) / size ** 2
    return save("basecolor", col, pal["base"], True), save("normal", nrm, (.5, .5, 1), False), save("orm", np.stack([ao, rough, np.zeros(n)], 1), (1, .8, 0), False), use


TILE = {}


def material(name, maps=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; m.use_backface_culling = True
    if maps:
        base, nrm, orm = maps; L = nt.links.new
        def tex(im, y): t = nt.nodes.new("ShaderNodeTexImage"); t.image = im; t.location = (-700, y); return t
        L(tex(base, 300).outputs[0], b.inputs["Base Color"]); n = nt.nodes.new("ShaderNodeNormalMap"); n.location = (-350, -300); L(tex(nrm, -300).outputs[0], n.inputs["Color"]); L(n.outputs[0], b.inputs["Normal"])
        sp = nt.nodes.new("ShaderNodeSeparateColor"); sp.location = (-350, 0); L(tex(orm, 0).outputs[0], sp.inputs[0]); L(sp.outputs[1], b.inputs["Roughness"]); L(sp.outputs[2], b.inputs["Metallic"])
        grp = bpy.data.node_groups.get("glTF Material Output") or bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        if not grp.interface.items_tree: grp.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = grp; gn.location = (0, -400); L(sp.outputs[0], gn.inputs["Occlusion"])
    return m

"""Vertex tints for Unreal: its FBX importer keeps 8 bits per channel and nothing above 1, but the tints of the kit go from 0 to 2.
So the files carry rgb = sqrt(tint / 2), and the master materials undo it: tint = 2 * rgb * rgb. Alpha (baked occlusion) stays as it is.
encode(path) rewrites one binary FBX; a file that is already done (its colour layer is called Tint) is left alone.  Usage: python fbxtint.py file-or-folder ..."""
import struct, zlib, sys, os, glob
import numpy as np

def _read(b, p, big):
    """one node record -> (name, [raw properties], [children]) and the position after it; None at the closing null record"""
    if big: end, n, _ = struct.unpack_from('<QQQ', b, p); p += 24
    else: end, n, _ = struct.unpack_from('<III', b, p); p += 12
    k = b[p]; name = b[p + 1:p + 1 + k]; p += 1 + k
    if end == 0: return None, p
    P = []
    for _ in range(n):
        t = b[p:p + 1]; q = p + 1
        if t in b'CB': q += 1
        elif t == b'Y': q += 2
        elif t in b'IF': q += 4
        elif t in b'LD': q += 8
        elif t in b'SR': q += 4 + struct.unpack_from('<I', b, q)[0]
        else: q += 12 + struct.unpack_from('<I', b, q + 8)[0]
        P.append(bytes(b[p:q])); p = q
    C, nul = [], False                                                             # nul: the record closes its children with an empty one
    while p < end:
        c, p = _read(b, p, big)
        if c is None: nul = True; break
        C.append(c)
    return [name, P, C, nul], end

def _write(out, nd, big):
    name, P, C, nul = nd; at = out.tell(); h = 24 if big else 12; pr = b''.join(P); out.write(b'\0' * h + bytes([len(name)]) + name + pr)
    for c in C: _write(out, c, big)
    if nul: out.write(b'\0' * (h + 1))
    end = out.tell(); out.seek(at); out.write(struct.pack('<QQQ' if big else '<III', end, len(P), len(pr))); out.seek(end)

def _array(p):
    n, enc, k = struct.unpack_from('<III', p, 1); d = p[13:13 + k]; return np.frombuffer(zlib.decompress(d) if enc else d, {b'd': '<f8', b'f': '<f4'}[p[:1]])

def encode(path, change=True):
    b = open(path, 'rb').read(); assert b[:20] == b'Kaydara FBX Binary  ', path; ver = struct.unpack_from('<I', b, 23)[0]; big = ver >= 7500; p = 27; top = []
    while True:
        nd, p = _read(b, p, big)
        if nd is None: break
        top.append(nd)
    foot = b[p:]; hit = 0

    def walk(L):
        nonlocal hit
        for nd in L:
            if nd[0] == b'LayerElementColor':
                nm = next(c for c in nd[2] if c[0] == b'Name'); col = next(c for c in nd[2] if c[0] == b'Colors')
                if nm[1][0][5:] == b'Tint': continue
                a = _array(col[1][0]).reshape(-1, 4).copy(); a[:, :3] = np.sqrt(np.clip(a[:, :3], 0, 2) / 2); z = zlib.compress(a.astype('<f8').tobytes(), 1); col[1][0] = b'd' + struct.pack('<III', a.size, 1, len(z)) + z; nm[1][0] = b'S' + struct.pack('<I', 4) + b'Tint'; hit += 1
            else: walk(nd[2])
    if change:
        walk(top)
        if not hit: return 0
    import io; out = io.BytesIO(); out.write(b[:27])
    for nd in top: _write(out, nd, big)
    out.write(b'\0' * (25 if big else 13)); e = out.tell()
    # footer: 16 bytes id, zeros up to a multiple of 16, then version, zeros, magic; the padding depends on the position
    pad = (16 - (e + 20) % 16) % 16 or 16; tail = foot[-(4 + 120 + 16):]; out.write(foot[:16] + b'\0' * 4 + b'\0' * pad + tail)
    if not change: return out.getvalue() == b                                    # self-test: an unchanged file must come out byte for byte
    t = path + '.tmp'; open(t, 'wb').write(out.getvalue()); os.replace(t, path); return hit

if __name__ == '__main__':
    F = [f for a in sys.argv[1:] for f in (sorted(glob.glob(a + '/**/*.fbx', recursive=True)) if os.path.isdir(a) else [a])]; n = 0
    for f in F: n += encode(f) > 0
    print(len(F), 'files,', n, 'changed')

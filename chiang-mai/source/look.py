"""quick look. blender.sh look.py <style> <asset[,asset]> out.png [az=30 el=12 w=900 h=640 spp=20 zoom=1 at=x,y,z dist= lens=40 ground=paver eng=CYCLES|BLENDER_EEVEE]; several views: separate them with a word + ; fast.sh does that"""
import sys, os, math, numpy as np, time, bpy
ARG = sys.argv[sys.argv.index('--') + 1:]; ENG = 'CYCLES'
def hand():
    """give the job to the warm render server (srv.sh) if it runs"""
    import json, ctypes
    D = 'work/srv'; K = ctypes.windll.kernel32; K.OpenProcess.restype = ctypes.c_void_p; K.CloseHandle.argtypes = [ctypes.c_void_p]; K.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    def alive():
        try: p = int(open(f'{D}/pid').read())
        except (OSError, ValueError): return False
        h = K.OpenProcess(0x1000, False, p)
        if not h: return False
        c = ctypes.c_ulong(); K.GetExitCodeProcess(h, ctypes.byref(c)); K.CloseHandle(h); return c.value == 259
    if '+' not in ARG or os.environ.get('CM_SERVER') or not alive(): return False
    o = f'{D}/j_{os.getpid()}'; json.dump(dict(arg=ARG, env={k: os.environ.get(k, '') for k in ('CM_TEX', 'CM_VT', 'BC_VIEW')}), open(o + '.tmp', 'w', encoding='utf8')); os.replace(o + '.tmp', o + '.json'); t = time.time()
    while not os.path.exists(o + '.out'):
        time.sleep(.25)
        if not alive() and not os.path.exists(o + '.out'):
            [os.remove(o + e) for e in ('.json', '.part') if os.path.exists(o + e)]; return False      # the server went away: do it here
    print(open(o + '.out', encoding='utf8').read(), flush=True); os.remove(o + '.out'); return True
if hand(): os._exit(0)
from cm import stage as Q, out as O, assets as A
KEEP = {}
def scene(st, names, kw):
    Q.clear(); x = 0.; P = [A.build(n, st) for n in names.split(',')]; W = [p.v[:, 0].max() - p.v[:, 0].min() for p in P]; tot = sum(W) + 1.2 * float(kw.get('gap', 1)) * (len(P) - 1); x = -tot / 2; O.FOGK[0] = float(kw.get('fog', min(1., 16. / max(1., .5 * max(np.linalg.norm(p.v.max(0) - p.v.min(0)) for p in P))))); lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for n, p, w in zip(names.split(','), P, W): dx = x - p.v[:, 0].min(); O.obj(p, n, st, (dx, 0, 0)); lo = np.minimum(lo, p.v.min(0) + [dx, 0, 0]); hi = np.maximum(hi, p.v.max(0) + [dx, 0, 0]); x += w + 1.2 * float(kw.get('gap', 1)); print(st, n, p.tris(), 'tris', np.round(p.v.max(0) - p.v.min(0), 2), flush=True)
    if kw.get('ground', 'paver') != 'none': Q.ground(st, 3000, kw.get('ground', 'scalepave' if st == 'S' else 'paver'), float(kw.get('gz', 0)))
    Q.world(st)
    if 'lamp' in kw: v = [float(x) for x in kw['lamp'].split(',')]; Q.lamp(v[:3], v[3] if len(v) > 3 else 60, st=st)
    return lo, hi
def view(a):
    kw = dict(x.split('=', 1) for x in a if '=' in x); st, names, path = [x for x in a if '=' not in x][:3]
    t = time.time(); key = (st, names, *(kw.get(k) for k in ('gap', 'fog', 'ground', 'gz', 'lamp')))
    if KEEP.get('key') == key:                                                    # same models as in the last view: only camera and sun are new
        lo, hi = KEEP['box']; [bpy.data.objects.remove(o) for o in list(bpy.context.scene.objects) if o.type == 'CAMERA' or (o.type == 'LIGHT' and o.data.type == 'SUN')]
    else: lo, hi = scene(st, names, kw); KEEP.update(key=key, box=(lo, hi))
    Q.sun(st, *( [float(v) for v in kw['sun'].split(',')] if 'sun' in kw else [])); c = (lo + hi) / 2; r = np.linalg.norm(hi - lo) / 2; to = np.array([float(v) for v in kw['at'].split(',')]) if 'at' in kw else c; az, el = math.radians(float(kw.get('az', 30))), math.radians(float(kw.get('el', 10))); lens = float(kw.get('lens', 40)); w, h = int(kw.get('w', 900)), int(kw.get('h', 640)); fov = 2 * math.atan(18 / lens) * min(1, h / w); d = float(kw.get('dist', r / math.sin(fov / 2) * .92 / float(kw.get('zoom', 1)))); eye = to + d * np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)]); eye[2] = max(eye[2], .25)
    Q.cam(eye, to, lens); os.environ['CM_VT'] = kw.get('vt', '').replace('_', ' '); print('built', round(time.time() - t, 1), flush=True); Q.render(os.path.abspath(path), w, h, int(kw.get('spp', 20)), float(kw.get('expo', dict(N=-.40, H=1.75, S=.68)[st])), eng=kw.get('eng', ENG), threads=int(kw.get('threads', 0))); print('done', round(time.time() - t, 1))

if '+' not in ARG: view(ARG)
else:                                                                           # many views in one session on the graphics chip
    ENG = 'BLENDER_EEVEE'; v = []
    for x in ARG + ['+']:
        if x != '+': v.append(x); continue
        if v:
            try: view(v)
            except Exception as e: KEEP.clear(); import traceback; traceback.print_exc(); print('FAILED', v[:2], flush=True)
        v = []

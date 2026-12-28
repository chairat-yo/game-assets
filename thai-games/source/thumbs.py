"""run.py thumbs.py outdir k/n|ids -> one square-ish picture per asset; ids kids:Name for characters"""
import sys, os, bpy, numpy as np, time, math
from mathutils import Vector
from tg.core import *
from tg import stage as st, assemble, pose
from tg.clips import CLIPS
out, sel = sys.argv[1], sys.argv[2]; R_ = list(assemble.reg()); T0 = time.time()
if sel.startswith('kids'): ids = [f'kids:{n}' for n in ('Juk', 'Klae', 'Ko', 'Pia', 'Mali', 'Kaew', 'Thong', 'Suda', 'Aisha')]
elif '/' in sel: k, n = map(int, sel.split('/')); ids = R_[k::n]
else: ids = sel.split(',')
stage(('#d3e9ee', '#f4f1dd'), res=(400, 320), samples=12); os.makedirs(out, exist_ok=True)
CL = dict(Juk='idle', Klae='idle', Ko='wai', Pia='clap', Mali='ram_wong', Kaew='ram_wong', Thong='idle', Suda='cheer', Aisha='clap')
for i in ids:
    have = set(bpy.data.objects)
    if i.startswith('kids:'): n = i[5:]; k = assemble.kid(n); c = CL[n] if CL[n] in CLIPS else 'idle'; pose.apply(k.rig, pose.solve(CLIPS[c]['fn'](.25)), None, k.face); bpy.context.view_layer.update(); P = np.array([[x, y, z] for x in (-.26, .26) for y in (-.15, .15) for z in (0, 1.09)]); camera(*st.frame_cam(P, (.28, -1, .18), 62, 1.25, 1.10), 62); i = n
    else: r = st.inst(i); r.location = (0, 0, 0); bpy.context.view_layer.update(); b = st.bounds()[i]; o = r; P = np.array([(r.matrix_world @ v.co)[:] for v in r.data.vertices]); Q = [np.array([(c.matrix_world @ v.co)[:] for v in c.data.vertices]) for c in r.children if 'leaves' in c.name]; P = np.concatenate([P, *Q]); f = np.ptp(P, axis=0); d = (.42, -1, .95) if f[2] < .16 * max(f[0], f[1]) else (.42, -1, .42); camera(*st.frame_cam(P, d, 62, 1.25, 1.14), 62)
    render(f'{out}/{i}.png')
    for o in set(bpy.data.objects) - have:
        if not o.use_fake_user: bpy.data.objects.remove(o)
print(len(ids), f'{time.time() - T0:.1f}s')

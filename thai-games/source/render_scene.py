"""run.py render_scene.py out.png id W samples t[,t2..] [crop x0,x1,y0,y1]"""
import sys, time, bpy
from tg.core import *
from tg import stage as st, scenes, assemble
from tg.geo import *
out, id, W, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); ts = [float(x) for x in sys.argv[5].split(',')]; T0 = time.time(); c = scenes.SC[id]
stage(c['bg'], c['sun'], res=(W, int(W * 9 / 16)), samples=K); set_light(*c.get('light', ()))
scenes.static(c)
I = c['fn'](ts[0], c['T']); A = st.Actor(I); print('built', len(I), f'{time.time() - T0:.1f}s', flush=True)
camera(c['cam'][0], c['cam'][1], c['cam'][2])
if len(sys.argv) > 6: a, b, p, q = map(float, sys.argv[6].split(',')); r = bpy.context.scene.render; r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = a, b, p, q
for k, t in enumerate(ts):
    if k or True: A.pose(I if not k else c['fn'](t, c['T'])); set_time((t * c.get('wn', 2)) % 1); render(out if len(ts) == 1 else out.replace('.png', f'_{k:03d}.png')); print(k, f'{time.time() - T0:.1f}s', flush=True)

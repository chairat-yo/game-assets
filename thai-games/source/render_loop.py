"""run.py render_loop.py outdir id W fps samples k/n -> every n-th frame of the seamless loop of a hero scene (village, river, kites, evening) or a game set"""
import sys, os, time, bpy
from tg.core import *
from tg import stage as st, scenes, games, games2
out, id, W, fps, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); k, n = map(int, sys.argv[6].split('/')); os.makedirs(out, exist_ok=True); T0 = time.time()
if id in scenes.SC:
    c = scenes.SC[id]; T, wn = c['T'], c.get('wn', 2); stage(c['bg'], c['sun'], res=(W, int(W * 9 / 16)), samples=K); set_light(*c.get('light', ())); scenes.static(c); f = lambda t: c['fn'](t, T); camera(c['cam'][0], c['cam'][1], c['cam'][2])
else:
    g = games.G[id]; T, wn = g['sec'], max(1, round(g['sec'] / 4)); stage(('#d3e9ee', '#f4f1dd'), res=(W, int(W * .8)), samples=K); f = lambda t: st.evaluate(g, t); camera(*st.frame_cam(np.concatenate([st.cloud(f(x)) for x in np.arange(8) / 8])), 62)
N = round(T * fps); A = None; done = 0
for j in range(k, N, n):
    p = f'{out}/{id}_{j:04d}.png'
    if os.path.exists(p): continue
    I = f(j / N); A = A or st.Actor(I); A.pose(I); set_time((j / N * wn) % 1); render(p); done += 1
    if time.time() - T0 > float(os.environ.get('TG_SLICE', 1e9)): break
print(id, 'frames', N, 'rendered', done, f'{time.time() - T0:.1f}s')

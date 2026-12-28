"""run.py sheet_games.py outdir W ids|all[:k/n] t   -> one preview still per game"""
import sys, time, traceback, os
from tg.core import *
from tg import assemble, stage as st, games, games2
from tg.geo import R
OUT, W, ids, t = sys.argv[1], int(sys.argv[2]), sys.argv[3], 0
allg = list(games.G); 
if ids.startswith('all'): k, n = (map(int, ids.split(':')[1].split('/')) if ':' in ids else (0, 1)); ids = allg[k::n]
else: ids = ids.split(',')
if 'new' in sys.argv: ids = [i for i in ids if not os.path.exists(f'{OUT}/{i}.png')]
K = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5].isdigit() else 8
stage(('#d3e9ee', '#f4f1dd'), res=(W, int(W * .8)), samples=K)
import bpy, math
for i in ids:
    g = games.G[i]; t0 = time.time(); have = set(bpy.data.objects)
    try:
        t = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != 'best' else st.best_t(g); items = st.evaluate(g, t); A = st.Actor(items); A.pose(items); set_time(t); camera(*st.frame_cam(np.concatenate([st.cloud(st.evaluate(g, x)) for x in (t, .4, .7)])), 62); render(f'{OUT}/{i}.png'); print(i, len(items), f'{time.time() - t0:.1f}s', flush=True)
    except Exception as e: print('FAIL', i, repr(e)[:300], traceback.format_exc().strip().split('\n')[-3][:200], flush=True)
    for o in set(bpy.data.objects) - have:
        if not o.use_fake_user: bpy.data.objects.remove(o)

"""run.py strip.py outdir W ids t0 t1 n [samples] -> n frames of each game set from one fixed camera (motion check)"""
import sys, time, os, math, bpy
from tg.core import *
from tg import stage as st, games, games2
OUT, W, ids = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); a, b, n = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]); K = int(sys.argv[7]) if len(sys.argv) > 7 else 6
os.makedirs(OUT, exist_ok=True); stage(('#d3e9ee', '#f4f1dd'), res=(W, int(W * .8)), samples=K)
for i in ids:
    g = games.G[i]; have = set(bpy.data.objects); T0 = time.time()
    try:
        A = st.Actor(st.evaluate(g, a)); camera(*st.frame_cam(np.concatenate([st.cloud(st.evaluate(g, x)) for x in (0, .25, .5, .75)])), 62)
        for j in range(n): t = a + (b - a) * j / n; A.pose(st.evaluate(g, t)); set_time(t % 1); render(f'{OUT}/{i}_{j:02d}.png')
        print(i, f'{time.time() - T0:.1f}s', flush=True)
    except Exception as e: import traceback; print('FAIL', i, repr(e)[:300], traceback.format_exc().strip().split('\n')[-3][:200], flush=True)
    for o in set(bpy.data.objects) - have:
        if not o.use_fake_user: bpy.data.objects.remove(o)

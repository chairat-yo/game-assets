"""run.py check_overlap.py -> kids that pass through the scenery of their set (by bounding box, so leaves overhead also count)"""
import sys, types, math
sys.path.insert(0, '.')
import numpy as np
from tg import stage as st, games, games2
B = st.bounds(); bad = 0
for id, g in games.G.items():
    d = st.fit(g); w = {}
    for t in np.arange(30) / 30:
        s = st.evaluate(g, t); D = [i for i in s if i[0] == 'p' and i[1] in {x[0] for x in st.TALL + st.LOW + st.DECK}]; K = [i for i in s if i[0] == 'k']
        for q in D[:4]:
            b = B[q[1]]; inv = np.linalg.inv(q[2])
            tr = q[1] in ('small_tree', 'coconut_palm', 'areca_palm', 'frangipani', 'mango_tree', 'sugar_palm', 'tung', 'lantern_pole')
            for k in K:
                for nm, r in (('hips', .10), ('foot.L', .05), ('foot.R', .05), ('head', .17)):
                    p = k[2] @ np.r_[k[3]['H'][nm] + (k[3]['G'][nm] @ [0, 0, .17] if nm == 'head' else 0), 1]; l = (inv @ p)[:3]; sc = np.linalg.norm(q[2][:3, 0]); m = r / sc
                    x0, y0, z0, x1, y1, z1 = b[:6]
                    if tr: x0, y0, x1, y1 = -.10, -.10, .10, .10
                    e = max(x0 - l[0], l[0] - x1, y0 - l[1], l[1] - y1) * sc; 
                    if l[2] < z1 + m and e < r: key = (q[1], k[1]); w[key] = max(w.get(key, 0), r - e)
    for k, v in w.items():
        if v > .03: print(f'{id:20s} {k[0]:16s} {k[1]:6s} {v:.3f}'); bad += 1
print(bad, 'overlaps')

"""four copies of a ground tile side by side: shows whether the seams meet. blender.sh tiles2.py -- out.png S Name w d"""
import sys, os; A = sys.argv[sys.argv.index('--') + 1:]
from cm import stage as Q, out as O, assets as AS; import math
for i in range(0, len(A), 5):
    path, st, n, w, d = A[i:i + 5]; w, d = float(w), float(d); Q.clear(); p = AS.build(n, st); me = O.mesh(p, n, st); m = max(w, d)
    for a in (-.5, .5):
        for b in (-.5, .5): O.obj(me, n, st, (a * w, b * d, 0))
    Q.ground(st, 3000, 'scalepave' if st == 'S' else 'ground', -.9); Q.world(st); Q.sun(st); Q.cam((m * .55, -m * 1.55, m * 1.15), (0, -m * .08, 0), 40); Q.render(os.path.abspath(path), 960, 720, 16, dict(N=-.35, H=1.75, S=.68)[st], eng='BLENDER_EEVEE')

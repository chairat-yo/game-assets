"""run.py look.py out.png ids W [view x,y,z] -> freshly built assets, large, side by side (nothing cached)"""
import sys, bpy, time
from tg import assemble
out, ids, W = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]); v = tuple(map(float, sys.argv[4].split(','))) if len(sys.argv) > 4 else (.42, -1, .30)
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
G = []
for i in ids: t = time.time(); g = assemble.make(i); G.append(g); print(i, [len(o.data.loops) - 2 * len(o.data.polygons) for o in g], round(time.time() - t, 1))
assemble.sheet(G, out, len(ids), W=W, view=v, samples=16, bg=('#7fbfe4', '#dff0ea'))

"""run.py sheet_pose.py out.png kid clip[@t],clip... [view front|side|34] [cols]"""
import sys, bpy, time
from tg.core import *
from tg import pose, clips, assemble
out, kids, names = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(','); view = sys.argv[4] if len(sys.argv) > 4 else '34'; cols = int(sys.argv[5]) if len(sys.argv) > 5 else 6; t0 = time.time()
names = list(clips.CLIPS) if names == ['all'] else names; n = len(names); rows = -(-n // cols); cx, cz = .95, 1.22
for i, s in enumerate(names):
    c, _, t = s.partition('@'); k = assemble.kid(kids[i % len(kids)]); pose.apply(k.rig, pose.solve(clips.CLIPS[c]['fn'](float(t or 0))), face=k.face); r, q = divmod(i, cols); k.rig.location = ((q - (cols - 1) / 2) * cx, 0, -(r - (rows - 1) / 2) * cz - .5); k.rig.rotation_mode = 'XYZ'; k.rig.rotation_euler[2] = {'front': 0, '34': -.6, 'side': -1.57, 'back': 3.14}[view]
stage(('#e9ead9', '#e9ead9'), res=(1800, int(1800 * rows * cz / (cols * cx))), samples=12); camera((0, -30, 6), (0, 0, 0), ortho=cols * cx if cols * cx > rows * cz else rows * cz); render(out); print(round(time.time() - t0, 1))

"""run.py check_motion.py k/n  -> pops, loop seams, sliding feet and sunk feet for every game set"""
import sys, numpy as np, time
from tg import stage as st, games, games2
k, n = map(int, sys.argv[1].split('/')); T0 = time.time()
for gid in list(games.G)[k::n]:
    g = games.G[gid]; fps = 16; N = max(24, int(g['sec'] * fps)); F = []; ok = True
    try:
        for j in range(N): F.append(st.evaluate(g, j / N))
    except Exception as e: print('FAIL', gid, repr(e)[:200], flush=True); continue
    if len({tuple(i[1] for i in f) for f in F}) != 1: print(gid, 'ITEM LIST CHANGES', {len(f) for f in F}); continue
    msg = []
    for a, it in enumerate(F[0]):
        if it[0] == 'k':
            P = {b: np.array([(f[a][2] @ np.r_[f[a][3]['H'][b], 1])[:3] for f in F]) for b in ('hand.L', 'hand.R', 'foot.L', 'foot.R', 'head')}
            for b, X in P.items():
                V = np.linalg.norm(np.roll(X, -1, 0) - X, axis=1); A = np.linalg.norm(np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0), axis=1); j = A.argmax()
                if A.max() > (.20 if 'hand' in b else .16): msg.append(f"{it[1]}.{b} jerk {A.max():.2f}@{j / N:.2f}")
            for b in ('foot.L', 'foot.R'):
                X = P[b]; low = X[:, 2] < X[:, 2].min() + .012; V = np.linalg.norm((np.roll(X, -1, 0) - X)[:, :2], axis=1) * fps; both = low & np.roll(low, -1)
                if both.sum() > 3 and np.median(V[both]) > .30: msg.append(f"{it[1]}.{b} slides {np.median(V[both]):.2f}m/s")
                if X[:, 2].min() < .035 and 'river' not in g['base'] and 'water' not in g['base']: msg.append(f"{it[1]}.{b} sunk z={X[:, 2].min():.3f}")
        else:
            X = np.array([f[a][2][:3, 3] for f in F]); A = np.linalg.norm(np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0), axis=1)
            z = np.array([np.linalg.norm(f[a][2][:3, 0]) for f in F]); A = A * (np.minimum(z, np.minimum(np.roll(z, 1), np.roll(z, -1))) > .08)
            if A.max() > .25: msg.append(f"{it[1]} jerk {A.max():.2f}@{A.argmax() / N:.2f}")
    if msg: print(gid, N, '|', '; '.join(sorted(set(msg))[:12]), flush=True)
print('done', time.time() - T0)

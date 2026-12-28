import sys
from tg import assemble, geo
R = assemble.reg(); out = []
for i, r in R.items():
    if r['mod'] not in sys.argv[1].split(','): continue
    m = r['fn'](); m = geo.join(list(m)) if isinstance(m, tuple) else m; lo, hi = m.bb(); out.append(f"{i} x[{lo[0]:.2f},{hi[0]:.2f}] y[{lo[1]:.2f},{hi[1]:.2f}] z[{lo[2]:.2f},{hi[2]:.2f}]")
print(' | '.join(out))

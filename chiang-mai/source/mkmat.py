import sys, json; sys.path.insert(0, '.')
from cm import assets as A, geo as G, tex
A.load(); tex.load(); import cm.t_neo
GL = {'glow': (1., .55, .18), 'glowcold': (.55, .9, .75), 'glowred': (1., .12, .06), 'glowwhite': (1, .92, .8)}; o = {}
for n in sorted(set(tex.MK) | set(GL)):
    k = 'Glow' if n in GL else 'Veil' if n in tex.SOFT else 'Masked' if n in tex.MASK else 'Glass' if n in ('glass', 'crystal') else 'Lumen' if n == 'lumen' else 'Surface'; q = dict(kind=k)
    if k == 'Glow': q['colour'] = GL[n]
    s = {'glaze': dict(Coat=.6, CoatRoughness=.1), 'celadon': dict(Coat=.6, CoatRoughness=.1), 'crackle': dict(Coat=.6, CoatRoughness=.1), 'lacquer': dict(Coat=.5, CoatRoughness=.12), 'carpaint': dict(Coat=.8, CoatRoughness=.06), 'carcoat': dict(Coat=.8, CoatRoughness=.06), 'glass': dict(Opacity=.55), 'crystal': dict(Opacity=.26)}.get(n)
    if s: q['set'] = s
    if k == 'Surface' and G.both(n): q['two'] = 1
    o[n] = q
json.dump(o, open('../unreal/materials.json', 'w'), indent=0); print(len(o), {k: sum(1 for v in o.values() if v['kind'] == k) for k in ('Glow', 'Masked', 'Veil', 'Glass', 'Lumen', 'Surface')}, [n for n in o if o[n]['kind'] == 'Masked'])

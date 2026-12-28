"""open edges of the finished mesh, grouped into loops: name"""
import sys,numpy as np
from animal import model
for name in sys.argv[sys.argv.index('--')+1:]:
    g=model.load(name); F=g['faces']; E=[]
    for q,k in ((F.q,4),(F.t,3)):
        for i in range(k): E.append(np.stack([q[:,i],q[:,(i+1)%k]],1))
    E=np.concatenate(E); S=np.sort(E,1); u,c=np.unique(S,axis=0,return_counts=True); b=u[c==1]; print(name,'edges',len(u),'open',len(b),'shared by 3+',int((c>2).sum()))
    par={}
    def find(a):
        while par.setdefault(a,a)!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for x,y in b: par[find(int(x))]=find(int(y))
    L={}
    for x in np.unique(b): L.setdefault(find(int(x)),[]).append(x)
    m={p:g['mask'](p) for p in set(g['M']['part'])}
    for k,ix in sorted(L.items(),key=lambda t:-len(t[1])): v=g['v'][ix]; print('  loop of',len(ix),'centre (x,f,z)',np.round([v[:,0].mean(),-v[:,1].mean(),v[:,2].mean()],3),'size',np.round(np.ptp(v,0),3),[p for p in m if m[p][ix].any()])

"""Builds the breeds:  ./py.sh build.py [out=folder] [style=realistic|cartoon|both] [part=1/3] [missing=1] [dogs] [cats] [name,name ...]
Without names every breed is built. part=k/n builds only every n-th breed, so that several copies can share the work.
missing=1 leaves the files that are already there: to go on after an interruption."""
import sys,os,re,time,json,unicodedata
HERE=os.path.dirname(os.path.abspath(__file__))
def slug(t): t=unicodedata.normalize('NFKD',t).encode('ascii','ignore').decode().lower(); return re.sub('[^a-z0-9]+','-',t.replace("'",'')).strip('-')
def own(key,coat):
    """breeds that share a pattern (the many tricolour hounds) each get a saddle, socks and blaze of their own"""
    import zlib; r=[((zlib.crc32(key.encode())>>(6*i))&63)/63*2-1 for i in range(5)]; o=[]
    for l in coat:
        l=(l,) if isinstance(l,str) else tuple(l)
        if l[0]=='saddle' and len(l)>2: l=(l[0],l[1],l[2]+.055*r[0],*l[3:])
        elif l[0]=='socks' and len(l)>2 and l[2]>.2: l=(l[0],l[1],l[2]*(1+.30*r[1]),*l[3:])
        elif l[0]=='blaze' and len(l)>2: l=(l[0],l[1],l[2]*(1+.35*r[2]),*l[3:])
        o.append(l)
    return o
def breeds():
    from pets.breeds_dogs import B as D; from pets.breeds_cats import B as C
    o={('cats/' if b['kind']=='cat' else 'dogs/')+slug(k):b for B in (D,C) for k,b in B.items()}; return {k:dict(b,coat=own(k,b['coat'])) if any(l[0]=='saddle' for l in b['coat']) else b for k,b in o.items()}
def main(a):
    o=dict(out=os.path.join(HERE,'..','models'),style='both',part='1/1'); names=[]; kinds=[]
    for x in a:
        if x in('dogs','cats'): kinds.append(x)
        elif '=' in x: k,v=x.split('=',1); o[k]=v
        else: names+=x.split(',')
    A=breeds(); L=[k for k in A if (not kinds or k[:4] in kinds)]
    if names: L=[k for k in A if k.split('/')[1] in names or k in names]; miss=[n for n in names if not any(k==n or k.split('/')[1]==n for k in A)]; assert not miss,miss
    k,n=map(int,o['part'].split('/')); L=L[k-1::n]
    from pets import pack
    for s in L:
        kind,nm=s.split('/')
        for st in (('realistic','cartoon') if o['style']=='both' else (o['style'],)):
            p=os.path.join(o['out'],kind,st,nm+'.glb'); os.makedirs(os.path.dirname(p),exist_ok=True); t=time.time()
            if o.get('missing') and os.path.exists(p): continue
            try: r=(pack.realistic if st=='realistic' else pack.cartoon)(nm,A[s],p); print('%-46s %-9s %5.1fs %.2f MB  tris %s  foot miss %.3f %s  floor %s %s  step %s'%(s,st,time.time()-t,r['bytes']/1e6,r['tris'],r['miss'],r['worst'],r['body'],r['legs'],r['step']),flush=True)
            except Exception as e: import traceback; print('FAILED',s,st,repr(e),flush=True); traceback.print_exc()
if __name__=='__main__': main(sys.argv[1:])

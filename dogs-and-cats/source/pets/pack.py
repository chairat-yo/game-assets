"""One breed, one style -> one game file."""
import numpy as np,os,re,time,unicodedata
from . import acts,kern as K,fields as F,model,rig,moves,bake,paint,hair,glb,presets
from .imgs import encode,srgb8
from .shape import nrm
_w={}; _a={}
def base(kind):
    """weights of the species on both levels of detail"""
    if kind not in _w: S=model.shared(kind); _,W=rig.weights(S); _w[kind]=(S,W)
    return _w[kind]
def once(k,f):
    if k not in _a: _a[k]=f()
    return _a[k]
def tri(f): return np.concatenate([f[:,[0,1,2]],f[:,[0,2,3]]],1).reshape(-1,3)
def used(*F_):
    """keep only the vertices some face needs"""
    ids=np.unique(np.concatenate([f.ravel() for f in F_])); m=np.full(ids.max()+1,-1); m[ids]=np.arange(len(ids)); return ids,[m[f] for f in F_]
COARSE=('claw','teeth','tongue','toe')
def faces(S):
    """index lists shared by all breeds of a species: (skin LOD0, eyes LOD0, skin LOD1, eyes LOD1, vertices)"""
    co=np.isin(S.part,COARSE); f0=np.concatenate([tri(S.f0[S.show0&~S.eye0&~np.repeat(co,4)]),tri(S.f1[co])]); e0=tri(S.f0[S.eye0&S.show0]); f1=tri(S.f1[S.show1&~S.eyeface1]); e1=tri(S.f1[S.eyeface1&S.show1]); ids,L=used(f0,e0,f1,e1); return ids,L
def card_colour(S,c,C,size):
    """coat colour at the root of every lock, from the pattern without strand shading"""
    im=once(('lut',id(C.idx)),lambda: None); g=np.zeros((size*size,3),np.float32); g[C.idx]=C.lock; u=(S.uv[S.f0[c['root']]]*c['b'][...,None]).sum(1); x=np.clip((u*size).astype(int),0,size-1); o=g[x[:,1]*size+x[:,0]]; bad=~o.any(1); o[bad]=C.col.mean(0)
    # neighbouring locks lie in the same light: even out small differences of colour between them, but keep the edges of markings
    if len(o)>50 and 'v' in c:
        p=c['v'].reshape(len(o),-1,3)[:,0]; k=np.floor(p/.055).astype(np.int64); u,i=np.unique(k@np.int64([1,4096,16777216]),return_inverse=True); n=np.bincount(i); m=np.stack([np.bincount(i,o[:,j])/n for j in range(3)],1)[i]; w=.62*np.clip(1.6-np.abs(m-o).sum(1)/(.10+.55*m.sum(1)/3),0,1)[:,None]; o=(o*(1-w)+m*w).astype(np.float32)
    return o
def under(S,kind,vol,ix,size,n=512):
    """the skin below the locks is a little darker than their tips, as in a real coat: multiplier per texel"""
    if not vol: return np.ones(len(ix),np.float32)
    def zmap(): Z=model.zones(S); k=sorted(Z); uv=F.uvmap(kind)['uv'].reshape(-1,8); im,cv=K.raster(S.q1,0,uv,np.ones(len(uv),np.uint8),np.stack([Z[i] for i in k],1).astype(np.float32),n); K.dilate(im,cv,8); return k,im.reshape(n*n,-1)
    k,Z=once(('zones',kind),zmap); w=np.array([min(1.,vol[i][2]/90.)*float(np.clip(vol[i][1]/.10,0,1)) if i in vol and len(vol[i])>2 else 0. for i in k],np.float32); d=np.clip(Z@w,0,1); y,x=np.divmod(ix,size); return 1-.24*d[(y*n//size)*n+(x*n//size)]
def both(i): """the same triangles seen from either side, so that light falls on both alike"""; t=i.reshape(len(i),-1,3); return np.concatenate([t,t[:,:,::-1]],1).reshape(len(i),-1)
def two(g,H,F0_,F1_,v,n,uv,jx,jw,col=None):
    """both levels of detail on one set of vertices: those of LOD1 come first, and its accessors end after them.
    F0_, F1_: index lists. Returns (attributes LOD0, attributes LOD1, new F0_, new F1_)"""
    a=np.zeros(len(v),bool); b=a.copy(); a[np.concatenate([np.ravel(f) for f in F1_])]=True; b[np.concatenate([np.ravel(f) for f in F0_])]=True; o=np.r_[np.flatnonzero(a),np.flatnonzero(b&~a)]; m=np.full(len(v),-1); m[o]=np.arange(len(o)); at=g.geometry(v[o],n[o],uv[o],jx[o],jw[o],H,None if col is None else col[o]); k=int(a.sum()); return at,g.head(at,k,v[o][:k],H),[m[f] for f in F0_],[m[f] for f in F1_]
HANG=('drop','pend','long','button')
QUICK=bool(os.environ.get('PETS_QUICK'))      # fast previews: small coat picture, only the Idle clip
ONLY=[c for c in os.environ.get('PETS_CLIPS','Idle' if QUICK else '').split(',') if c]      # or only the named clips
def realistic(name,br,path,size=1024 if QUICK else 2048,q=(82,)):
    """br: dict(kind, num, coat=(type, length factor, changes), paint, eye, nose, ..., height in metres)"""
    t=time.time(); kind=br['kind']; S,W=base(kind); co=presets.coat(br['hair'],br.get('length',1.),**br.get('hairx',{})); A=model.build(kind,lively(kind,br['num']),co['vol']); br=dict(br,fur=br.get('fur') or co['fur'],hang=A.d.p['EAR'] in HANG); A.sk=sk=rig.skeleton(A.d); m=moves.Mover(sk,A.d,(A.v1,W[0][:S.nv],W[1][:S.nv],A.thick)); H=br['height']; ids,(f0,e0,f1,e1)=once(('faces',kind),lambda: faces(S)); vi=S.vi[ids]; g=glb.Glb(); t1=time.time()
    ix,c,C=bake.colour(kind,br,size,1024); c=c*under(S,kind,co['vol'],ix,size)[:,None]; sh=bake.sheet(kind,br['fur'],size,1024); cov=once(('cov',kind,size),lambda: np.load(F.maps(kind,size)['base']+'_cov.npy')); img=encode(bake.image(ix,c,size,cov,6),'jpg',q[0]); t2=time.time()
    T=lambda d,n,mi='image/jpeg': g.image(d,n,mi); tc,tn,tr=T(img,'Coat'),T(sh['nmap'],'Fur_Normal'),T(sh['orm'],'Fur_Roughness'); te=T(once(('eye',kind,str(br.get('eye','brown'))),lambda: encode(paint.eye_image(kind,br.get('eye','brown')),'jpg',90,False)),'Eyes')
    g.material(name=slug(name)+'_Coat',pbrMetallicRoughness=dict(baseColorTexture=dict(index=tc),metallicRoughnessTexture=dict(index=tr),metallicFactor=0),normalTexture=dict(index=tn),doubleSided=True,extensions=dict(KHR_materials_specular=dict(specularFactor=.42))); g.ext.add('KHR_materials_specular'); g.material(name=slug(name)+'_Eyes',pbrMetallicRoughness=dict(baseColorTexture=dict(index=te),metallicFactor=0,roughnessFactor=.08))
    at,a1,(f0,e0),(f1,e1)=two(g,H,(f0,e0),(f1,e1),A.v[vi],A.n[vi],S.uv[ids],W[0][vi],W[1][vi]); P0=[dict(attributes=at,indices=g.index(f0),material=0),dict(attributes=at,indices=g.index(e0),material=1)]; P1=[dict(attributes=a1,indices=g.index(f1),material=0),dict(attributes=a1,indices=g.index(e1),material=1)]
    cd=model.cards(A,co['vol'],W,seed=br.get('seed',1),ncol=hair.NC/hair.STRIP) if co['vol'] else None; V=[]; I0=[]; I1=[]; n=0; o=0; rg=np.random.default_rng(2)
    def add(p,col,idx,half): nonlocal o; V.append(dict(p,col=col.astype(np.float32))); I0.append(idx.ravel()+o); I1.append(idx[half].ravel()+o); o+=len(p['v'])
    if cd: n=cd['m']; k=np.array([.94,.94,1.08,1.08,1.20,1.20],np.float32)[None,:,None]; cc=(card_colour(S,cd,C,1024)[:,None]*k*rg.uniform(.975,1.025,(n,1,1))).reshape(-1,3); add(cd,cc,both(model.card_index(n).reshape(n,-1)),np.arange(n)%2==0)
    if co.get('cords'): L_,N_=co['cords']; q_=model.cords(A,W,L_*br.get('length',1.),N_,br.get('seed',1)); cc=(card_colour(S,q_,C,1024)[:,None]*rg.uniform(.86,1.10,(q_['m'],1,1))*np.repeat((.80,.94,1.03,1.06,1.05,1.05),3)[:q_['nv']][None,:,None]).reshape(-1,3); add(q_,cc,q_['f'],np.arange(q_['m'])%2==0)
    if kind=='cat' and br.get('whiskers',1): w=hair.whiskers(A,W,length=.95*br.get('whiskers',1)); add(w,w['col'],both(model.card_index(w['m']).reshape(w['m'],-1)),np.arange(w['m'])>=0)
    if V:
        cat=lambda k: np.concatenate([p[k] for p in V]); th=T(once('atlas',hair.atlas),'Hair','image/png'); g.material(name=slug(name)+'_Hair',pbrMetallicRoughness=dict(baseColorTexture=dict(index=th),metallicFactor=0,roughnessFactor=.72),alphaMode='MASK',alphaCutoff=.38,extensions=dict(KHR_materials_specular=dict(specularFactor=.42))); ah,b1,(i0,),(i1,)=two(g,H,(np.concatenate(I0),),(np.concatenate(I1),),cat('v'),cat('n'),cat('uv'),cat('ix'),cat('w'),np.clip(cat('col'),0,1)); P0.append(dict(attributes=ah,indices=g.index(i0),material=2)); P1.append(dict(attributes=b1,indices=g.index(i1),material=2))
    r=finish(g,name,br,sk,m,H,P0,P1,path); r['log']='%s: shape %.1fs, colour %.1fs, rest %.1fs, %.2f MB, %d locks'%(name,t1-t,t2-t1,time.time()-t2,r['bytes']/1e6,n); return r
def slug(s): s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode(); return re.sub('[^A-Za-z0-9]+','_',s).strip('_')
def finish(g,name,br,sk,mv,H,P0,P1,path,style='realistic'):
    name=slug(name); top=g.node(name=name,extras=dict(species=br['kind'],breed=br.get('title') or name,style=style,withers_height_m=H)); ch=[]; skin=g.skeleton(sk,H,ch); g.j['meshes']+=[dict(name=name+'_LOD0',primitives=P0),dict(name=name+'_LOD1',primitives=P1)]; b=g.node(name=name+'_LOD0',mesh=0,skin=skin); l=g.node(name=name+'_LOD1',mesh=1,skin=skin); g.j['nodes'][b]['extensions']={'MSFT_lod':{'ids':[l]}}; g.j['nodes'][b]['extras']={'MSFT_screencoverage':[.25,.0]}; g.ext.add('MSFT_lod'); g.j['nodes'][top]['children']=ch+[b]; g.j['scenes'].append(dict(name=name,nodes=[top])); info={}; miss=(0.,'')
    low=leg=(9.,'')
    for c,x in moves.clips(mv).items():
        if ONLY and c not in ONLY: continue
        fps=60 if c in acts.FASTEST else 30 if c in acts.FAST else 20; fr,w=moves.sample(mv,x,fps); g.clip(c,fr,fps*1.); low=min(low,(round(mv.deepest[0],3),c)); leg=min(leg,(round(mv.deepest[1],3),c)); g.j['animations'][-1]['extras']=dict(loop=x[1],**(x[4] if len(x)>4 else {}),**({'speed':round(x[3]*H,3)} if x[3] else {})); miss=max(miss,(float(w),c)); info[c]=[round((len(fr)-1)/fps,3),int(x[1])]+([round(x[3]*H,3)] if x[3] else [])
    n=g.save(path); tris=lambda P_: sum(g.j['accessors'][p['indices']]['count'] for p in P_)//3; return dict(name=name,bytes=n,tris=[tris(P0),tris(P1)],clips=info,miss=round(miss[0],3),worst=miss[1],body=low,legs=leg,step=(round(g.step[0]),)+g.step[1:])
# ---------------------------------------------------------------- cartoon
AVG=dict(BL=1.06,LEG=.52,CW=.18,WW=.14,HW=.14,HL=.42,MZ=.42,SW=1.,STOP=.6,EL=.46,EW=.36,NL=.21,NT=1.05,BONE=1.1,PAW=1.05,MW=1.,DOME=.3,TL=.6,TT=.036,ER=.105,FLEW=.2)
def caricature(kind,num):
    """the breed drawn by a character designer: what is special about it is pushed further, then head, eyes and paws grow and the body gets compact"""
    from . import body as Bd
    p=dict(Bd.DOG if kind=='dog' else Bd.CAT,**num); q=dict(num); cat=kind=='cat'
    for k,a in AVG.items(): q[k]=a+(p[k]-a)*(1.14 if k not in('MZ','HL','ER','DOME') else 1.)
    q['HL']=float(np.clip(p['HL']*(1.42 if not cat else 1.38),.50,.80)); q['MZ']=float(np.clip(p['MZ']*(.74 if p['MZ']>.25 else .95) if not cat else p['MZ']*.92,.085,.42)); q['SW']*=1.06; q['DOME']=min(1.,p['DOME']+.38); q['STOP']=min(1.,p['STOP']+.22); q['CHK']=p['CHK']+.18
    q['ER']=min(.150,p['ER']*1.62) if not cat else min(.175,p['ER']*1.30); q['MW']=p['MW']*(.92 if not cat else 1.); q['MD']=p['MD']*(.90 if not cat else 1.); q['EX']=p['EX']*(1.09 if not cat else 1.12); q['EH']=p['EH']-.022; q['EOPEN']=(64,46,-46) if not cat else (62,46,-44); q['ETILT']=p['ETILT']*.35; q['ELOOK']=(.34,.93,.05) if not cat else (.26,.95,.04); q['EDEEP']=.78 if not cat else .84; q['SMILE']=1.; q['TEETH']=.55
    q['BL']=max(.74,q['BL']*.84); q['LEG']=float(np.clip(q['LEG']*.80,.22,.50)); q['BONE']=max(1.,q['BONE'])*1.26; q['PAW']=max(1.,q['PAW'])*1.52; q['NL']=max(.08,q['NL']*.66); q['NT']=q['NT']*(.90 if not cat else .94); q['CW']=max(.15,q['CW']); q['WW']=max(.135,q['WW']*1.04); q['HW']=max(.135,q['HW']); q['FW']=max(p['FW'],q['CW']*.60+.018*q['BONE']); q['RW']=max(p['RW'],q['HW']*.76+.016*q['BONE']); q['TUCK']=p['TUCK']*.7; q['TT']=max(.030,q['TT'])*1.42; q['TL']=q['TL']*1.02; q['NOSE']=p['NOSE']*(.92 if not cat else 1.05); q['FLEW']=p['FLEW']*.7; q['WR']=p['WR']*.6; q['EL']=q['EL']*.90 if q['EL']<.46 or p['EAR'] not in('cat','bat','wide','prick') else .414+(q['EL']-.46)*.45; q['EW']=q['EW'] if q['EW']<.44 else .44+(q['EW']-.44)*.5; q['HP']=p['HP']*.6; q['MUS']=p['MUS']*.6
    if p['TAIL'] in('curl','dcurl'): q['TAIL']='roll'; q['TL']=max(.46,q['TL']*1.10); q['TT']=max(.056,q['TT']*1.35)      # one fat roll, clear of the back
    return q
# what a character designer would push further on single breeds: factors on top of the caricature
PUSH={'Pug':dict(BL=.92,CW=1.14,WW=1.24,HW=1.12),'Dachshund':dict(BL=1.24,LEG=.92),'Labrador':dict(CW=1.10,WW=1.14,TT=1.30),'Husky':dict(CW=1.12,WW=.92),'Malamute':dict(CW=1.12,WW=.96),'Shiba':dict(CW=1.08,WW=1.14,BL=.95),'Akita':dict(CW=1.06,WW=1.08),'Corgi':dict(BL=1.06,WW=1.12,HW=1.14),'Bulldog':dict(CW=1.12,BL=.94),'Siamese':dict(CW=.86,WW=.86,LEG=1.12,NL=1.5),'Oriental':dict(CW=.86,WW=.86,LEG=1.12,NL=1.5),'Greyhound':dict(CW=1.05,WW=.84,LEG=1.10,NL=1.3),'Maine Coon':dict(TL=1.12,TT=1.2,BONE=1.08),'Norwegian Forest':dict(TL=1.10,TT=1.2),'Siberian':dict(TT=1.2),'Munchkin':dict(LEG=.88),'Persian':dict(WW=1.14,CW=1.10),'British':dict(WW=1.14,CW=1.10),'Sphynx':dict(WW=1.22,NL=1.2),'Dalmatian':dict(LEG=1.06),'Great Dane':dict(LEG=1.10,NL=1.2),'Chihuahua':dict(EL=1.10,EW=1.08),'French Bulldog':dict(EL=1.06)}
def lively(kind,num):
    """the realistic face: eyes that are open and near each other look awake and kind, a small pointed opening in a wide rim looks stern"""
    from . import body as Bd
    p=dict(Bd.DOG if kind=='dog' else Bd.CAT,**num); q=dict(num); a,b,c=p['EOPEN']
    if kind=='cat': q['EOPEN']=(min(68,a+8),min(46,b+6),max(-43,c-7)); q['ETILT']=p['ETILT']*.76; q['ER']=p['ER']*1.05
    else: f=float(np.clip((.24-p['MZ'])/.08,0,1)); q['EOPEN']=(min(70,a+5),min(48,b+7),max(-42,c-5)); q['ETILT']=p['ETILT']*.6; q['ER']=p['ER']*(1.07-.20*f); q['EX']=p['EX']*(.93-.03*f); q['SMILE']=max(p.get('SMILE',0.),.40)*(1-f)+.10*f; q['FLEW']=p['FLEW']+.06*f; q['NOSE']=p['NOSE']*(1+.02*f)
    return q
def push(title,q):
    for k,f in PUSH.items():
        if k in title:
            for a,x in f.items(): q[a]=q[a]*x
    return q
TUFT=((0.,.66,.40),(.16,.94,.56),(.34,1.0,.58),(.53,.88,.48),(.71,.64,.32),(.87,.34,.16))      # along one lock: place, half width, height
TV=3*len(TUFT)+1      # corners of one lock
def tufts(A,coat,W4,seed=1):
    """solid locks for the cartoon coats: three-sided leaves with a full belly and a soft bent tip, in the colour of the skin below"""
    s=A.s; Z=model.zones(s); rng=np.random.default_rng(seed); q=s.q1; v,n=A.v1,A.n1; D=A.D; a=v[q]; ar=.5*np.linalg.norm(np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]),axis=1); out=[]
    for k,c in coat.items():
        crest='body' not in coat and k in('crown','mane','ears')
        if len(c)<3 or c[1]<=.065 or k not in('cheek','chest','breech','legs','ruff','tail','ears','crown','beard','must','brow')+(('mane',) if crest else ()): continue
        num=max(3,int(.78*c[2]*(3.4 if crest else 1.)*dict(cheek=.085,chest=.07,ruff=.030,tail=.050,ears=.045,crown=.030,beard=.085,must=.060,brow=.060).get(k,.035))); L=min(c[1],.17)*dict(ears=.95,crown=.95,beard=1.25,must=1.05,brow=1.05).get(k,1.50); pdf=ar*np.clip(Z[k][q].mean(1),0,1)**2*(s.show1&~s.eyeface1)
        if k=='ruff': pdf=pdf*np.clip((.45-n[q][:,:,2].mean(1))/.25,0,1)      # none on the nape: they stand up when the head goes down
        if k=='mane': pdf=pdf*np.clip(n[q][:,:,2].mean(1)/.25,0,1)      # the crest runs down the nape, not over the chest
        if pdf.sum()<=0: continue
        half=v[q][:,:,0].mean(1)>.004; pdf=pdf*half; pick=[]; cand=rng.choice(len(q),num*14,p=pdf/pdf.sum()); pts=v[q[cand]].mean(1); gap=L*.46
        for i,p0 in enumerate(pts):          # spread out evenly
            if all(np.linalg.norm(p0-pts[j])>gap for j in pick): pick.append(i)
            if len(pick)>=num//2+1: break
        f=cand[pick]; f=f[s.M['nose'][q[f]].max(1)<.25]      # none out of the nose leather
        if len(f)<1: continue
        p0=v[q[f]].mean(1); N=nrm(n[q[f]].mean(1)); d=nrm(D[q[f]].mean(1)); d=nrm(d-N*(d*N).sum(1,keepdims=True)); fall=dict(beard=(.10,-.30,-.95),must=(.45,-.10,-.80),brow=(.30,-.85,-.10)).get(k); d=d if fall is None else nrm(d*.25+np.array(fall)); z=Z[k][q[f]].mean(1); ll=(L*rng.uniform(.8,1.15,len(f))*(.55+.45*np.clip(z,0,1)))[:,None]; d1=nrm(d+N*.42); d2=nrm(d*.9+N*.10+np.array([0,0,-.35])); b=nrm(np.cross(d1,N)); r0=p0-N*ll*.10; w=ll*(.37 if k!='ears' else .17)
        # a smooth tuft: wide and full near the root, then a long taper that swings to one side
        sw=rng.choice([-1.,1.],len(f))[:,None]*rng.uniform(.25,.60,(len(f),1)); d2=nrm(d2+b*sw); c=r0-d*ll*.06; V=[]; NN=[]; t0=0.
        for t,wp,tp in TUFT:
            m_=(t+t0)/2; u=nrm(d1*(1-m_)**1.2+d2*m_*1.15); c=c+u*ll*1.12*(t-t0); t0=t; up=nrm(N-u*(N*u).sum(1,keepdims=True)); sd=nrm(np.cross(u,up))
            V+=[c-sd*w*wp,c+sd*w*wp,c+up*w*tp]; NN+=[nrm(N-b*.40),nrm(N+b*.40),N]
        u=nrm(d1*.0+d2); V.append(c+u*ll*1.12*(1-t0)); NN.append(nrm(N+d*.3)); j=q[f,0]; V=np.stack(V,1); V[...,2]=np.maximum(V[...,2],.008+.10*np.clip(V[...,2],-.15,0)+.015); NN=np.stack(NN,1); S_=[[0,2,5],[0,5,3],[2,1,4],[2,4,5],[1,0,3],[1,3,4]]; e_=TV-4; F_=np.array([[x+3*i for x in y] for i in range(len(TUFT)-1) for y in S_]+[[e_,e_+2,e_+3],[e_+2,e_+1,e_+3],[e_+1,e_,e_+3]])
        if crest and k!='ears': c_=s.q1; h_=s.h[c_].mean(1)-9*((np.abs(s.a[c_].mean(1)-.38)>.12)|(s.ear[c_].max(1)>.05)|(s.head[c_].min(1)<.8)); f=np.full(len(f),int(h_.argmax()))      # the whole crest has one colour, also where it grows out of bare skin
        out.append((V,NN,j,f))
    if not out: return None
    V=np.concatenate([o[0] for o in out]); NN=np.concatenate([o[1] for o in out]); j=np.concatenate([o[2] for o in out]); f=np.concatenate([o[3] for o in out]); mir=A.M['mirror']; V=np.concatenate([V,V*[-1,1,1]]); NN=np.concatenate([NN,NN*[-1,1,1]]); m=len(V)//2; uv=s.uv[s.f1[f]].mean(1); ix=W4[0][j]; w=W4[1][j]; jm=mir[j]
    # colour of the mirrored lock: the mirrored face
    qm=np.sort(mir[s.q1[f]],1); look={tuple(x):i for i,x in enumerate(np.sort(s.q1,1).tolist())}; fm=np.array([look[tuple(x)] for x in qm.tolist()]); uvm=s.uv[s.f1[fm]].mean(1); I=(np.arange(m)[:,None,None]*TV+F_).reshape(m,-1); I2=((np.arange(m)+m)[:,None,None]*TV+F_[:,::-1]).reshape(m,-1); return dict(v=V.reshape(-1,3).astype(np.float32),n=NN.reshape(-1,3).astype(np.float32),uv=np.repeat(np.r_[uv,uvm],TV,0).astype(np.float32),ix=np.repeat(np.r_[ix,W4[0][jm]],TV,0),w=np.repeat(np.r_[w,W4[1][jm]],TV,0),f=np.r_[I,I2].reshape(-1,3),m=2*m)
def outward(v,n): c=v.reshape(-1,n,3); return nrm((c-c.mean(1,keepdims=True)).reshape(-1,3))
def ropes(A,W4,length,seed=1,num=250):
    """the cords of the Puli and its relatives as thick drawn ropes"""
    s=A.s; q=model.cords(A,W4,length*.92,num,seed,.0235); k=q['nv']; m=q['m']; q['v'][:,2]=np.maximum(q['v'][:,2],.006); f=q['f'].reshape(m,-1,3); mid=q['v'].reshape(m,k,3)[:,:-1].reshape(m,-1,3,3).mean(2,keepdims=True); mid=np.concatenate([np.repeat(mid,3,2).reshape(m,-1,3),q['v'].reshape(m,k,3)[:,-1:]],1); o=(q['v'].reshape(m,k,3)-mid); o[:,-1]=[0,0,-1.]; uv=np.repeat(s.uv[s.f0[q['root']]].mean(1),k,0); return dict(v=q['v'],n=q['n'],uv=uv.astype(np.float32),ix=q['ix'],w=q['w'],f=f.reshape(-1,3),f1=f[:m*3//5].reshape(-1,3),out=nrm(o.reshape(-1,3)),m=m)
def join(a,b):
    if a: a=dict(a,out=outward(a['v'],TV),f1=a['f'])
    if not (a and b): return a or b
    o=len(a['v']); r={k:np.r_[a[k],b[k]] for k in('v','n','uv','ix','w','out')}; return dict(r,f=np.r_[a['f'],b['f']+o],f1=np.r_[a['f1'],b['f1']+o],m=a['m']+b['m'])
LINE=(.018,.013,.022)
def toonvol(co):
    """thickness of the coat in the cartoon style; woolly coats become proper pompoms"""
    w=co['fur']=='curly' and max((c[0] for c in co['vol'].values()),default=0)>.045; f=dict(ruff=.34,tail=.36,breech=.30,chest=.26,cheek=.40,ears=.14,belly=.22,body=.24); long=lambda k,c: f.get(k,0)*c[1] if len(c)>1 and c[1]>.075 and co['fur'] in('long','medium','wavy') else 0.      # long hair is drawn as a full shape
    return {k:(max(c[0]*((1.75 if k in('crown','pom','legs','ears') else 1.35) if w and k not in('beard','must','face','cheek') else 1.15 if k!='beard' else .8),long(k,c)),)+tuple(c[1:]) for k,c in co['vol'].items()}
def woolly(A,S,co):
    """scissored curls make a bumpy outline, like a cloud"""
    if co['fur']!='curly' or A.kind!='dog' or A.thick.max()<.030: return
    k=np.clip((A.thick-.016)/.030,0,1)*(1-S.fixed); w=lambda p: np.clip(.62-K.worley(np.ascontiguousarray(p.astype(np.float32)),1/.105,seed=9,jitter=.8)[:,0],-.2,.6)*.050; b=lambda v: w(np.c_[np.abs(v[:,0]),v[:,1:]]); A.v=(A.v+A.n*(b(A.v)*S.T.up(k.astype(np.float32),False))[:,None]).astype(np.float32); A.v1=A.v[:S.nv]; A.n=K.vnormals(A.v,S.q0); A.n1=K.vnormals(A.v1,S.q1)
def whiskerlines(A,W4,n=3,sides=3):
    """whiskers as thin drawn strokes"""
    p=hair.whiskers(A,W4,n=n*3,length=.62); v=p['v'].reshape(-1,6,3); m=len(v)//2; V=[];F_=[];J=[];Wt=[]; r=.0034
    for i in range(m):
        if (i%(n*3))%3!=0 and (i%(n*3))//3>=0 and (i%(n*3))%3!=1: continue
        a,b=v[2*i],v[2*i+1]; c=np.array([a[:2].mean(0),a[2:4].mean(0),a[4:].mean(0),b[2:4].mean(0),b[4:].mean(0)]); t=nrm(np.gradient(c,axis=0)); s_=nrm(np.cross(t,[0,0,1.])); u=np.cross(s_,t); k=len(V)
        for j,w in enumerate((1.,.95,.8,.55)):
            for q in range(sides): th=q*2*np.pi/sides; V.append(c[j]+(s_[j]*np.cos(th)+u[j]*np.sin(th))*r*w)
        V.append(c[4]); L=len(V)-k; J+= [p['ix'][0]]*L; Wt+=[p['w'][0]]*L
        for j in range(3):
            for q in range(sides): a0,a1=k+j*sides+q,k+j*sides+(q+1)%sides; F_+=[(a0,a1,a1+sides),(a0,a1+sides,a0+sides)]
        for q in range(sides): F_.append((k+3*sides+q,k+3*sides+(q+1)%sides,k+4*sides))
    V=np.array(V); F_=np.array(F_); L=4*sides+1; c=V.reshape(-1,L,3).mean(1); T0=V[F_]; vol=np.einsum('ij,ij->i',T0[:,0]-c[F_[:,0]//L],np.cross(T0[:,1]-T0[:,0],T0[:,2]-T0[:,0])).reshape(len(c),-1).sum(1); f=F_.reshape(len(c),-1,3); f=np.where((vol<0)[:,None,None],f[:,:,::-1],f).reshape(-1,3); N=nrm(V-np.repeat(c,L,0)); return dict(v=V.astype(np.float32),n=N.astype(np.float32),ix=np.array(J),w=np.array(Wt,np.float32),f=f)
def cartoon(name,br,path,size=1024):
    t=time.time(); kind=br['kind']; S,W=base(kind); co=presets.coat(br['hair'],br.get('length',1.),**br.get('hairx',{})); vol=toonvol(co); fur='smooth'; A=model.build(kind,dict(push(br.get('title',name),caricature(kind,dict(br['num'],**br.get('drawn',{})))),**br.get('toon',{})),vol); woolly(A,S,co); A.sk=sk=rig.skeleton(A.d); m=moves.Mover(sk,A.d,(A.v1,W[0][:S.nv],W[1][:S.nv],A.thick)); m.toon=True; H=br['height']*br.get('toonsize',1.); ids,(f0,e0,f1,e1)=once(('faces',kind),lambda: faces(S)); vi=S.vi[ids]; g=glb.Glb(); t1=time.time()
    ix,c,C=bake.colour(kind,dict(br,fur=fur,lips=br.get('tooth_line',(46,30,36)),curls=br.get('curls',.085 if co['fur']=='curly' and kind=='dog' else 0),toonpaint=1,hang=A.d.p['EAR'] in HANG),size,size,True); cov=once(('cov',kind,size),lambda: np.load(F.maps(kind,size)['base']+'_cov.npy')); T=lambda d,n,mi='image/jpeg': g.image(d,n,mi); tc=T(encode(bake.image(ix,c,size,cov,6),'jpg',90,False),'Coat'); te=T(once(('teye',kind,str(br.get('eye','brown'))),lambda: encode(paint.eye_image(kind,br.get('eye','brown'),256,True),'jpg',93,False)),'Eyes')
    for nm,tx,ro in (('_Coat',tc,.95),('_Eyes',te,.35)): g.material(name=slug(name)+nm,pbrMetallicRoughness=dict(baseColorTexture=dict(index=tx),metallicFactor=0,roughnessFactor=ro),doubleSided=nm=='_Coat')
    g.material(name=slug(name)+'_Outline',pbrMetallicRoughness=dict(baseColorFactor=[0,0,0,1],metallicFactor=0,roughnessFactor=1),emissiveFactor=[float(x) for x in br.get('line',LINE)])
    # calm shading normals: light and shadow meet in one clean curve
    hold=np.clip(S.fixed+S.ear*.75+S.nose*.8,0,1); n1=nrm(K.Adj(S.q1,S.nv).smooth(A.n1,.62*(1-hold),14)); n0=nrm(S.T.up(n1,False)); n0=np.where((S.T.up(S.fixed,False)>.5)[:,None],A.n,n0)
    v,n_,uv,jx,jw=A.v[vi],n0[vi],S.uv[ids],W[0][vi],W[1][vi]; tf=join(tufts(A,co['vol'],W,br.get('seed',1)),ropes(A,W,co['cords'][0]*br.get('length',1.),br.get('seed',1)) if co.get('cords') else None); fs0,fs1=f0,f1
    if tf: o=len(v); v=np.r_[v,tf['v']]; n_=np.r_[n_,tf['n']]; uv=np.r_[uv,tf['uv']]; jx=np.r_[jx,tf['ix']]; jw=np.r_[jw,tf['w']]; fs0=np.r_[f0,tf['f']+o]; fs1=np.r_[f1,tf['f1']+o]
    at,a1,(fs0,e0),(fs1,e1)=two(g,H,(fs0,e0),(fs1,e1),v,n_,uv,jx,jw)
    # the drawn line: the skin once more, a little larger and inside out; the fine mesh for LOD0, the cage for LOD1
    wd=np.ones(S.nv,np.float32); part=S.part; ad=K.Adj(S.q1,S.nv); wv,wi=W[1][:S.nv],W[0][:S.nv]; on=lambda names: (wv*np.isin(wi,[sk.i[k] for k in names])).sum(1)
    for k,x in dict(ear=.8,claw=.55,toe=.75,soleF=.8,soleH=.8,mouth=.05,lid=.30).items(): fc=S.q1[part==k].ravel(); wd[fc]=np.minimum(wd[fc],x)
    hw=on(['Head','Jaw']); dent=((ad.smooth(A.v1,1.,3)-A.v1)*A.n1).sum(1); dent=np.maximum(np.clip((dent-.0002)/.0010,0,1),np.clip((((ad.smooth(A.v1,1.,8)-A.v1)*A.n1).sum(1)-.0010)/.0025,0,1)); dent=hw*np.clip(ad.smooth(dent.astype(np.float32),.6,2)*1.9,0,1); wd=wd*(1-dent)*(1-.45*S.head*np.clip((S.a-.98)/.10,0,1))*(1-(.93*S.head*np.clip((S.a-.66)/.12,0,1)*np.clip((S.h+.26)/.10,0,1)*np.clip(1.35-np.abs(A.v1[:,0])/(.30*A.d.SU),0,1) if kind=='cat' else 0.))      # no stray lines in the hollows of the face, a thinner one round the muzzle
    big=((ad.smooth(A.v1,1.,8)-A.v1)*A.n1).sum(1); lg=on([a+g_ for g_ in('_L','_R') for a in('UpperArm','Thigh','Scapula')]); inner=np.clip(-A.n1[:,0]*np.sign(A.v1[:,0])*2.2+np.clip(-A.n1[:,2],0,1)*1.2,0,1); fold=(1-hw)*np.clip(np.maximum(np.clip((big-.0022)/.0050,0,1),np.clip(1-np.abs(lg-.5)/.46,0,1)*inner),0,1); fold=np.clip(ad.smooth(fold.astype(np.float32),.6,2)*1.5,0,1)      # in the armpit and the groin the line dives under the skin
    bend=sum(np.clip(4*on([a+g_])*on([b+g_]),0,1) for g_ in('_L','_R') for a,b in(('Thigh','Shin'),('Shin','Hock'),('UpperArm','Forearm'))); wd=wd*(1-.55*bend); crook=sum(np.clip(7*on(['Shin'+g_])*on(['Hock'+g_])+1.6*np.clip(on(['Hock'+g_])-.35,0,1)*np.clip((A.v1[:,2]-.55*A.d.L*.5)/(.10*A.d.L),0,1),0,1) for g_ in('_L','_R'))*np.clip(.25-A.n1[:,1]*1.6,0,1); crook=np.clip(ad.smooth(crook.astype(np.float32),.6,2)*1.5,0,1)      # thinner where a leg folds; at the front of the hock it dives under the skin
    wd=wd*(1-.55*np.clip(S.nose,0,1)); wd=ad.smooth(wd.astype(np.float32),.5,1)*.0074*br.get('linew',1.)*(1-fold); wd=wd*(1-crook); off=(wd+.0012-.0075*dent-.0085*fold-.0060*crook).astype(np.float32); keep=~np.isin(part,('eye','teeth','tongue','mouth','lid','claw'))&S.show1&(dent[S.q1].mean(1)<.55); dn=np.clip(dent*2.5,0,1).astype(np.float32)      # in a hollow the skin may fold over itself: there the direction of the wider surroundings counts, and the deepest part has no line at all
    ns=nrm(ad.smooth(A.n1.astype(np.float32),.8,12)); N1=nrm(A.n1*(1-dn[:,None])+ns*dn[:,None]).astype(np.float32); d0=S.T.up(dn,False)[:,None]; N0=nrm(A.n*(1-d0)+nrm(S.T.up(ns.astype(np.float32),False))*d0).astype(np.float32)
    def hull(vv,nn,o_,f,w_): u,(f,)=used(tri(f)[:,::-1]); return [vv[u]+nn[u]*o_[u][:,None],-nn[u],w_[0][u],w_[1][u],f]
    X=[]; ex=[(tf['v']+tf['out']*.0050,-tf['n'],tf['ix'],tf['w'],tf['f'][:,::-1],tf['f1'][:,::-1])] if tf else []
    if kind=='cat' and br.get('whiskers',1): w_=whiskerlines(A,W); ex.append((w_['v'],w_['n'],w_['ix'],w_['w'],w_['f'],w_['f']))
    for l,h_ in enumerate((hull(A.v,N0,S.T.up(off,False),S.q0[np.repeat(keep,4)],W),hull(A.v1,N1,off,S.q1[keep],(wi,wv)))):
        for e in ex: o=len(h_[0]); h_=[np.r_[h_[i],e[i]] for i in range(4)]+[np.r_[h_[4],e[4+l]+o]]
        X.append((g.geometry(h_[0].astype(np.float32),h_[1],np.zeros((len(h_[0]),2)),h_[2],h_[3],H),g.index(h_[4])))
    P0=[dict(attributes=at,indices=g.index(fs0),material=0),dict(attributes=at,indices=g.index(e0),material=1),dict(attributes=X[0][0],indices=X[0][1],material=2)]; P1=[dict(attributes=a1,indices=g.index(fs1),material=0),dict(attributes=a1,indices=g.index(e1),material=1),dict(attributes=X[1][0],indices=X[1][1],material=2)]
    r=finish(g,name,br,sk,m,H,P0,P1,path,'cel-shaded'); r['log']='%s toon: %.1fs, %.2f MB, %d tufts'%(name,time.time()-t,r['bytes']/1e6,tf['m'] if tf else 0); return r

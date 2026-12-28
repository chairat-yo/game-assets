"""Quick clay pictures while modelling."""
import numpy as np
from . import kern as K
from .shape import nrm
def shots(items,path,views=((1,-.12,.10),),size=420,cols=None,span=None,aa=2,rays=6,aim=None):
    """items: list of (vertices, triangles, normals, colours or None). one row per view when there are several views, or a sheet"""
    ims=[]
    for v,t,n,c in items:
        lo,hi=v.min(0),v.max(0); 
        for d in views:
            d=np.asarray(d,float); a=(lo+hi)/2 if aim is None else np.asarray(aim,float); sp=span or max((hi-lo)[2]*1.12,np.linalg.norm((hi-lo)[:2])*.95); o=a+nrm(d)*4; ims.append(K.shot(v,t,n,dict(o=o,aim=a,ortho=sp),size,size,aa=aa,rays=rays,sun=(d[0]*.6-.5*d[1],d[1]*.6+.5*d[0],1.0),col=c)[...,:3])
    k=cols or (len(views) if len(views)>1 else int(np.ceil(np.sqrt(len(ims)*1.4)))); k=min(k,len(ims)); r=-(-len(ims)//k); s=size; o=np.full((r*s,k*s,3),.3,np.float32)
    for i,m in enumerate(ims): o[i//k*s:(i//k+1)*s,i%k*s:(i%k+1)*s]=m
    K.png(o,path)

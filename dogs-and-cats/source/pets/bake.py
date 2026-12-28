"""Joins pattern, strand shading and bare skin into the finished colour picture of one breed."""
import numpy as np
from . import kern as K,fields as F,coat as Co,paint as Pt
from .imgs import srgb8,encode
_c={}
def sheet(kind,name,size,pat):
    k=(kind,name,size,pat)
    if k not in _c: _c[k]=Co.sheet(*k)
    return _c[k]
def colour(kind,br,size=2048,pat=1024,toon=False):
    """linear colour of every covered texel. br: dict with coat (layers), fur (surface), eye, nose, lips, pads, claws, seed"""
    w_=br['num'].get('WR',0.); C=Pt.coat(kind,br['coat']+([('wrinkles',(.80 if kind=='cat' else .92)*min(1,w_)*(.6 if toon else 1.),br.get('folds',(w_ if kind=='cat' and w_>.3 else 0.)))] if w_>.15 else []),br.get('seed',1),toon,pat,br.get('inner','skin'),dict(smooth=.35,bare=0.,short=.6).get(br.get('fur','short'),.85),br.get('hang')); m=F.maps(kind,size); S=sheet(kind,br.get('fur','short'),size,pat)
    if toon and br.get('curls'): Pt.curls(C,br['curls'])
    look=np.zeros(pat*pat,np.int32); look[C.idx]=np.arange(C.N)
    if toon: idx=S['idx']; y,x=np.divmod(idx,size); src=Co.nearest(np.isin(np.arange(pat*pat),C.idx),pat)[(y*pat//size)*pat+(x*pat//size)]; c=C.col[look[src]]
    else:
        c=C.col[look[S['src']]]*S['shade'][:,None]; l=(c@np.float32([.2126,.7152,.0722]))[:,None]; c=(c+np.float32([.0165,.0148,.0142])*np.exp(-l/.014)*S['shade'][:,None]).astype(np.float32)      # black fur still shows its locks and the form below
    i,o,a=Pt.details(kind,m,br.get('eye','brown'),br.get('nose','black'),br.get('lips'),br.get('pads'),br.get('claws'),toon=toon); a=a[:,None]
    if toon:      # on a dark face the drawn mouth is a lighter line, or it would be lost
        l=(c[i]@np.float32([.2126,.7152,.0722]))[:,None]; g=Pt.regions(kind,m); q=((g['lip'][i]>g['nose'][i])&(np.array(m['m'])[i]>>1==F.PARTS.index('head')))[:,None]; o=np.where(q&(l<.045),c[i]*2.6+.035,o).astype(np.float32)
        if kind=='cat': q=(np.array(m['m'])[i]>>1==F.PARTS.index('lid'))[:,None]; o=np.where(q&(l<.030),c[i]*2.2+.030,o).astype(np.float32)
    c[i]=c[i]*(1-a)+o*a; return S['idx'],c.astype(np.float32),C
def image(idx,c,size,cov,pad=10):
    """picture with the colours carried a little past the island borders"""
    o=np.zeros((size*size,3),np.float32); o[idx]=c; o=np.ascontiguousarray(o.reshape(size,size,3)); K.dilate(o,cov.copy(),pad); z=~o.any(-1); o[z]=c[::97].mean(0); return srgb8(o)[::-1]

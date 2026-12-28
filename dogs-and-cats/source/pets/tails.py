"""Tail shapes as centre lines. Angles are in the side view: 180 = straight back, 90 = up, 270 = down, 0 = forward over the back."""
import numpy as np
# type -> (angle along the tail 0..1, sideways lean at the tip, radius along the tail relative to TT)
R0=[1.,.92,.80,.66,.50,.30]
T=dict(sabre=([208,234,246,238,222,206],0,R0),otter=([205,222,226,218,205,196],0,[1.35,1.3,1.1,.88,.62,.34]),level=([200,196,190,184,180,176],0,R0),flag=([180,165,158,160,166,170],0,R0),up=([140,112,100,96,90,84],0,[1.,.9,.78,.62,.46,.28]),
    sickle=([160,128,100,72,46,24],0,R0),curl=([128,74,8,-58,-128,-196],.55,[1.,.98,.92,.82,.66,.40]),dcurl=([126,60,-20,-110,-200,-290],.75,[1.,.95,.85,.74,.6,.42]),plume=([134,74,22,-6,-16,-12],.30,[1.,.95,.86,.74,.56,.34]),
    whip=([214,242,256,250,232,210],0,[1.,.72,.54,.40,.28,.16]),low=([212,240,254,248,234,216],0,R0),ring=([222,246,248,232,196,150],.12,R0),bob=([190,190,190,190,190,190],0,[1.15,1.15,1.1,1.0,.85,.6]),screw=([150,196,150,210,170,200],.6,[1.1,1.0,.9,.8,.7,.5]),dock=([128,122,118,116,114,112],0,[1.1,1.05,1.,.95,.85,.65]),
    roll=([112,80,30,-40,-115,-185],.34,[1.,1.12,1.18,1.14,1.0,.66]),
    cat=([204,228,234,216,188,152],0,[1.,.92,.88,.84,.78,.58]),catup=([112,98,92,94,104,120],0,[1.,.92,.88,.84,.78,.58]))
def curve(p,b,n=22,lean=False):
    """the cage is symmetric, so it is built on the curve without the sideways lean; the lean is added afterwards"""
    a,k_,r=T[p['TAIL']]; lean=k_*bool(lean); L=p['TL']; u=np.linspace(0,1,n); k=np.linspace(0,1,len(a)); th=np.radians(np.interp(u,k,a)); r=np.interp(u,k,r)*p['TT']; d=np.c_[lean*np.sin(u*np.pi*.5)**2,np.cos(th)*1.,np.sin(th)]; d/=np.linalg.norm(d,axis=1,keepdims=True); c=np.r_[np.zeros((1,3)),np.cumsum((d[1:]+d[:-1])*.5,axis=0)]/(n-1)*L+b; return np.c_[c,r].tolist()

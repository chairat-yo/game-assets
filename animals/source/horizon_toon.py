"""the drawn horizon of the viewer's cartoon scene: far hills, green hills, scalloped trees, toddy palms and field huts as flat shapes.
python horizon_toon.py out.webp [width]     360 degrees wide, from -1.2 to 18.8 degrees high"""
import sys,math,random
from PIL import Image,ImageDraw
W=int(sys.argv[2]) if len(sys.argv)>2 else 12288; SS=2; LO,HI=-1.2,18.8; K=W*SS/360; H=round((HI-LO)*K); r=random.Random(11)
im=Image.new('RGBA',(W*SS,H),(120,186,120,0)); d=ImageDraw.Draw(im); X=lambda a: a*K; Y=lambda l: H-(l-LO)*K
def poly(p,c):
    for o in (-360,0,360):
        if max(a for a,_ in p)+o>0 and min(a for a,_ in p)+o<360: d.polygon([(X(a+o),Y(l)) for a,l in p],fill=c)
def disc(a,l,q,c,sx=1.):
    for o in (-360,0,360): d.ellipse([X(a+o-q*sx),Y(l+q),X(a+o+q*sx),Y(l-q)],fill=c)
def ridge(step,lo,hi,seed,sharp=1.):
    """a line of hand-drawn looking hills: unequal spacing, steep on one side, long on the other"""
    q=random.Random(seed); P=[]; a=0.; up=True
    while a<360-step*.7: P.append((a,q.uniform(lo+(hi-lo)*.55,hi) if up else q.uniform(lo,lo+(hi-lo)*.35))); a+=step*q.uniform(.55,1.35)*(1.15 if up else .85); up=not up
    P=[(x-360,y) for x,y in P[-3:]]+P+[(x+360,y) for x,y in P[:3]]; out=[]
    for i in range(1,len(P)-2):
        (x0,y0),(x1,y1),(x2,y2),(x3,y3)=P[i-1:i+3]; n=max(6,int((x2-x1)*5)); m1=(y2-y0)/(x2-x0)*.5; m2=(y3-y1)/(x3-x1)*.5; h=x2-x1
        for k in range(n): t=k/n; tt=t; out.append((x1+h*t,(2*t**3-3*t*t+1)*y1+(t**3-2*t*t+t)*h*m1+(3*t*t-2*t**3)*y2+(t**3-t*t)*h*m2))
    return out
def hills(R,light,main,dx,dy):
    b=[(x,y) for x,y in R]; poly(b+[(b[-1][0],-2),(b[0][0],-2)],light); s=[(x+dx,max(-2,y*.93-dy)) for x,y in R]; poly(s+[(s[-1][0],-2),(s[0][0],-2)],main)
def tree(a,l,s,pal,q):
    """one round tree or a clump: scalloped outline, a lit crown and a few strokes of light"""
    dark,mid,lite=pal; n=q.randint(5,8); C=[]
    for i in range(n): t=(i+.5)/n*math.pi; C.append((a+math.cos(t)*s*1.05*q.uniform(.85,1.1),l+s*.55+math.sin(t)*s*.72*q.uniform(.85,1.12),s*q.uniform(.38,.56)))
    poly([(a-s*.12,l-.9),(a+s*.12,l-.9),(a+s*.07,l+s*.8),(a-s*.07,l+s*.8)],(116,92,84,255))
    disc(a,l+s*.72,s*.80,dark,1.18)
    for x,y,z in C: disc(x,y,z,dark)
    disc(a-s*.10,l+s*.86,s*.62,mid,1.18)
    for x,y,z in C:
        if y>l+s*.62: disc(x-z*.14,y+z*.16,z*.80,mid)
    for x,y,z in C:
        if y>l+s*.95: disc(x-z*.26,y+z*.34,z*.46,lite,1.15)
def fan(a,l,ang,R,c,vein,half=78,n=9):
    t=[math.radians(ang-half+2*half*i/(2*n)) for i in range(2*n+1)]; p=[(a,l)]+[(a+math.cos(u)*R*(1. if i%2 else .80),l+math.sin(u)*R*(1. if i%2 else .80)) for i,u in enumerate(t)]; poly(p,c)
    for k in range(1,n,2): u=math.radians(ang-half+2*half*(k+.5)/n); w=R*.018; e=(a+math.cos(u)*R*.72,l+math.sin(u)*R*.72); s=(a+math.cos(u)*R*.16,l+math.sin(u)*R*.16); ox,oy=-math.sin(u)*w,math.cos(u)*w; poly([(s[0]-ox,s[1]-oy),(s[0]+ox,s[1]+oy),(e[0]+ox*.4,e[1]+oy*.4),(e[0]-ox*.4,e[1]-oy*.4)],vein)
def palm(a,l,h,q):
    bend=q.uniform(-.07,.07)*h; w=.030*h+.05; T=[(a+bend*(t*t),l-.6+(h+.6)*t) for t in [i/14 for i in range(15)]]; wd=lambda i: w*(1.15-.45*i/14+.5*max(0,1-i/2.5)); trunk=(142,112,98,255); poly([(x-wd(i)*.5,y) for i,(x,y) in enumerate(T)]+[(x+wd(i)*.5,y) for i,(x,y) in reversed(list(enumerate(T)))],trunk); poly([(x+wd(i)*.08,y) for i,(x,y) in enumerate(T)]+[(x+wd(i)*.5,y) for i,(x,y) in reversed(list(enumerate(T)))],(112,86,88,255))
    for i in range(3,14,2): x,y=T[i]; poly([(x-wd(i)*.5,y),(x+wd(i)*.5,y+.02),(x+wd(i)*.5,y+.05),(x-wd(i)*.5,y+.035)],(98,74,78,255))
    x,y=T[-1]; R=.215*h+.30
    for k in range(4): an=q.uniform(-125,-55); fan(x+math.cos(math.radians(an))*R*.25,y+math.sin(math.radians(an))*R*.25,an,R*.62,(150,122,84,255),(122,96,72,255),42,5)
    N=9
    for lay,(c,v,k0,sc) in enumerate((((58,120,84,255),(44,98,76,255),1.,1.),((92,164,92,255),(66,132,84,255),.62,.84))):
        A=[-24+228*(i+.5*(lay))/(N-1) for i in range(N if lay==0 else N-4)]
        if lay: A=[14+152*(i+.5)/4 for i in range(4)]
        q.shuffle(A)
        for an in A: an+=q.uniform(-10,10); u=math.radians(an); k0_=k0*q.uniform(.86,1.22); s=(x+math.cos(u)*R*.56*k0_,y+math.sin(u)*R*.56*k0_); w=R*.022; ox,oy=-math.sin(u)*w,math.cos(u)*w; poly([(x-ox,y-oy),(x+ox,y+oy),(s[0]+ox,s[1]+oy),(s[0]-ox,s[1]-oy)],v); fan(s[0],s[1],an+q.uniform(-14,14),R*.50*sc*q.uniform(.84,1.16),c,v,64,7)
def hut(a,l,s):
    """a small farm hut on stilts, as they stand in the rice fields"""
    wood,wd2=(176,128,92,255),(142,98,80,255); roof,rf2=(206,146,92,255),(170,112,82,255)
    for x in (-.62,-.2,.25,.62): poly([(a+x*s-.03*s,l-.7),(a+x*s+.03*s,l-.7),(a+x*s+.03*s,l+.55*s),(a+x*s-.03*s,l+.55*s)],wd2)
    poly([(a-.72*s,l+.42*s),(a+.72*s,l+.42*s),(a+.72*s,l+.54*s),(a-.72*s,l+.54*s)],wood); poly([(a-.60*s,l+.54*s),(a+.05*s,l+.54*s),(a+.05*s,l+1.0*s),(a-.60*s,l+1.0*s)],wood); poly([(a-.42*s,l+.62*s),(a-.18*s,l+.62*s),(a-.18*s,l+.92*s),(a-.42*s,l+.92*s)],wd2)
    poly([(a-.95*s,l+.93*s),(a+.95*s,l+.93*s),(a+.55*s,l+1.48*s),(a-.55*s,l+1.48*s)],roof); poly([(a-.95*s,l+.93*s),(a+.95*s,l+.93*s),(a+.88*s,l+1.03*s),(a-.88*s,l+1.03*s)],rf2)
hills(ridge(19,1.2,7.6,3),(196,224,236,255),(176,211,229,255),1.6,.55)
hills(ridge(13,.8,4.3,8),(158,208,196,255),(140,195,184,255),1.1,.40)
hills(ridge(9,.2,2.3,21),(136,202,148,255),(118,187,138,255),.8,.26)
P1=((92,164,122,255),(112,182,130,255),(134,199,140,255)); P2=((62,136,94,255),(84,160,100,255),(118,186,108,255)); P3=((78,142,80,255),(108,170,84,255),(148,198,96,255))
q=random.Random(4); a=0.
while a<360: tree(a,.05,q.uniform(.55,1.05),P1,q); a+=q.uniform(.7,1.9) if q.random()<.86 else q.uniform(3.,6.)
B=[]; a=2.
while a<358: B.append((a,q.uniform(3.4,7.2))); a+=q.uniform(1.6,3.2) if q.random()<.45 else q.uniform(8,19)
for a,h in B: palm(a,-.2,h,q)
for a in (28.,121.,203.,296.,341.): hut(a,-.35,q.uniform(1.15,1.45))
a=0.
while a<360:
    if all(abs((a-b+180)%360-180)>2.2 for b in (28.,121.,203.,296.,341.)): tree(a,-.45,q.uniform(.42,1.15),P2 if q.random()<.6 else P3,q)
    a+=q.uniform(.55,1.5) if q.random()<.80 else q.uniform(2.5,6.)
poly([(0,-1.3),(360,-1.3)]+[(360-x*.5,-.62+.10*math.sin(x*.17)+.06*math.sin(x*.71)) for x in range(721)],(128,190,98,255))
im.resize((W,H//SS),Image.LANCZOS).save(sys.argv[1],lossless=False,quality=90,alpha_quality=100,method=6,exact=True); print(W,H//SS)

"""Kinds of coat: which surface the fur gets, how much it adds to the outline and where long hair grows.
region -> (thickness, hair length, number of locks, lift, droop, sheet column, width of a lock / length), in withers heights"""
def H(vol=0.,L=0.,n=0,lift=.38,droop=.45,col=0,w=.30): return (vol,L,n,lift,droop,col,w)
COAT=dict(
 bare=dict(fur='bare',vol={}),
 smooth=dict(fur='smooth',vol=dict(body=H(.003),ruff=H(.004))),
 short=dict(fur='short',vol=dict(body=H(.007),ruff=H(.012),chest=H(.006),breech=H(.006),tail=H(.012),cheek=H(.006))),
 double=dict(fur='medium',vol=dict(body=H(.016,.07,160,.30,.35),ruff=H(.034,.10,240),chest=H(.018,.09,60),belly=H(.010,.07,50),breech=H(.026,.11,130),tail=H(.036,.13,190,.45,.25),legs=H(.003),cheek=H(.018,.07,60))),
 spitz=dict(fur='long',vol=dict(body=H(.060,.125,400,.40,.32),ruff=H(.108,.165,480,.44,.30),chest=H(.065,.16,140),belly=H(.042,.12,120),breech=H(.080,.16,230),tail=H(.085,.19,320,.52,.12),legs=H(.016,.05,120,.35,.5),cheek=H(.055,.10,140),crown=H(.014))),
 collie=dict(fur='long',vol=dict(body=H(.040,.12,300,.32,.55),ruff=H(.080,.18,430,.36,.55),chest=H(.050,.18,150),belly=H(.045,.15,170,.2,.8),breech=H(.050,.18,200,.3,.7),tail=H(.050,.20,250,.42,.5),legs=H(.007,.07,60,.2,.7),cheek=H(.022,.08,60))),
 setter=dict(fur='medium',vol=dict(body=H(.010,.07,80,.18,.6),ruff=H(.016,.09,100),chest=H(.020,.13,110,.2,.8),belly=H(.030,.15,190,.1,1.1),breech=H(.028,.15,170,.2,.9),tail=H(.012,.19,230,.25,1.0),legs=H(.006,.07,110,.2,.8),ears=H(.004,.10,140,.10,.9))),
 spaniel=dict(fur='wavy',vol=dict(body=H(.012,.07,80,.18,.6),ruff=H(.018,.09,100),chest=H(.028,.13,130,.2,.8),belly=H(.040,.14,190,.1,1.1),breech=H(.028,.13,140,.2,.9),tail=H(.014,.10,90),legs=H(.022,.10,240,.25,.9),feet=H(.010,.05,60),ears=H(.008,.13,260,.10,.9))),
 shaggy=dict(fur='long',vol=dict(body=H(.050,.17,420,.26,.85),ruff=H(.060,.19,360,.28,.8),chest=H(.050,.18,150),belly=H(.050,.17,190,.1,1.1),breech=H(.050,.17,190),tail=H(.045,.18,200,.35,.7),legs=H(.045,.13,330,.3,.9),feet=H(.030,.07,90),cheek=H(.030,.11,120,.2,.9),crown=H(.030,.13,200,.35,.7),beard=H(.030,.12,150,.15,1.),must=H(.012,.10,120,.25,.8),brow=H(.012,.11,70,.7,.6),face=H(.008),ears=H(.010,.12,200,.12,.9))),
 silky=dict(fur='long',vol=dict(body=H(.026,.22,420,.10,1.3),ruff=H(.030,.22,320,.12,1.2),chest=H(.030,.20,140),belly=H(.050,.20,240,.05,1.3),breech=H(.030,.20,200),tail=H(.026,.20,200,.35,.7),legs=H(.030,.12,240,.15,1.1),feet=H(.020,.06,70),cheek=H(.018,.14,130,.12,1.1),crown=H(.010,.12,120,.25,.7),beard=H(.016,.13,140,.1,1.1),must=H(.006,.11,110,.15,1.),brow=H(.004,.07,30,.4,.8),ears=H(.004,.13,180,.10,.9))),
 powder=dict(fur='curly',vol=dict(body=H(.055,.06,360,.6,.1),ruff=H(.060,.06,240,.6,.1),chest=H(.050,.06,80,.6,.1),belly=H(.030,.06,60,.5,.2),breech=H(.050,.06,120,.6,.1),tail=H(.040,.14,190,.5,.3),legs=H(.050,.055,330,.6,.15),feet=H(.022,.045,60),cheek=H(.075,.06,170,.6,.1),crown=H(.085,.06,230,.6,.05),beard=H(.050,.05,120,.5,.2),must=H(.012,.05,60),face=H(.008),ears=H(.022,.07,170,.4,.4))),
 poodle=dict(fur='curly',vol=dict(body=H(.024,.035,150,.5,.1),ruff=H(.050,.04,150,.6,.1),chest=H(.036,.04,50,.6,.1),belly=H(.008),breech=H(.030,.04,50,.6,.1),tail=H(.004),pom=H(.085,.06,170,.6,.1),legs=H(.050,.04,220,.6,.1),cheek=H(.016),crown=H(.120,.05,170,.6,.05),ears=H(.022,.10,240,.2,.8))),
 curly=dict(fur='curly',vol=dict(body=H(.016,.03,140,.5,.1),ruff=H(.020,.03,80,.5,.1),chest=H(.014),belly=H(.010),breech=H(.014),tail=H(.012,.03,40,.5,.1),legs=H(.010),ears=H(.008,.04,60,.3,.4),crown=H(.004))),
 waterdog=dict(fur='curly',vol=dict(body=H(.036,.07,300,.45,.4),ruff=H(.040,.07,200,.45,.4),chest=H(.032,.07,70),belly=H(.026,.07,90),breech=H(.034,.07,120),tail=H(.026,.08,90),legs=H(.036,.07,280,.4,.5),feet=H(.018,.04,50),cheek=H(.030,.07,110,.3,.7),crown=H(.050,.08,190,.5,.5),beard=H(.030,.08,130,.3,.8),must=H(.014,.07,100,.3,.7),brow=H(.010,.07,50,.7,.6),face=H(.008),ears=H(.018,.09,190,.25,.7))),
 wire=dict(fur='wire',vol=dict(body=H(.013,.045,170,.40,.2),ruff=H(.016,.05,100,.4,.2),chest=H(.014,.06,50),belly=H(.016,.07,70),breech=H(.014,.06,60),tail=H(.014,.05,70,.4,.2),legs=H(.016,.05,170,.45,.3),cheek=H(.006,.04,30),beard=H(.026,.09,150,.35,.6),must=H(.012,.085,130,.4,.5),brow=H(.012,.08,70,.8,.3),face=H(.005))),
 terrier=dict(fur='wire',vol=dict(body=H(.014,.045,160,.35,.2),ruff=H(.016,.05,90,.35,.2),chest=H(.022,.08,80,.3,.6),belly=H(.030,.10,150,.1,1.),breech=H(.016,.06,60),tail=H(.014,.05,60,.4,.2),legs=H(.036,.075,300,.4,.5),feet=H(.016,.04,50),beard=H(.040,.13,210,.25,.7),must=H(.016,.12,170,.35,.5),brow=H(.014,.10,90,.8,.4),face=H(.005))),
 scruffy=dict(fur='wire',vol=dict(body=H(.030,.09,330,.42,.4),ruff=H(.036,.10,220,.42,.4),chest=H(.030,.10,80),belly=H(.030,.10,110,.2,.9),breech=H(.030,.10,130),tail=H(.028,.09,130,.5,.2),legs=H(.026,.07,240,.4,.5),feet=H(.012,.04,40),cheek=H(.030,.09,150,.5,.4),crown=H(.024,.09,170,.6,.2),beard=H(.030,.10,170,.35,.6),must=H(.014,.09,130,.4,.5),brow=H(.012,.09,80,.8,.3),face=H(.006),ears=H(.004,.05,60,.4,.2))),
 hound=dict(fur='wire',vol=dict(body=H(.018,.08,260,.34,.5),ruff=H(.020,.09,160,.34,.5),chest=H(.020,.09,70),belly=H(.020,.09,110,.2,.9),breech=H(.022,.09,110),tail=H(.016,.10,140,.35,.6),legs=H(.012,.06,160,.35,.5),cheek=H(.010,.06,60),crown=H(.008,.06,70,.4,.3),beard=H(.018,.09,140,.3,.7),must=H(.008,.08,100,.35,.6),brow=H(.008,.08,60,.7,.4),ears=H(.003,.05,60,.2,.6))),
 mountain=dict(fur='long',vol=dict(body=H(.028,.11,300,.30,.5),ruff=H(.048,.13,330,.34,.5),chest=H(.032,.13,110),belly=H(.030,.12,140,.15,.9),breech=H(.040,.14,180),tail=H(.044,.18,240,.40,.5),legs=H(.010,.07,130,.25,.7),cheek=H(.016,.08,60),ears=H(.004,.06,50,.15,.7))),
 cord=dict(fur='cord',vol=dict(body=H(.050),ruff=H(.050),chest=H(.045),belly=H(.030),breech=H(.050),tail=H(.040),legs=H(.045),feet=H(.020),cheek=H(.030),crown=H(.040),beard=H(.020),ears=H(.016)),cords=(.26,760)),
 # cats
 catshort=dict(fur='short',vol=dict(body=H(.014),ruff=H(.018),chest=H(.014),belly=H(.012),breech=H(.012),tail=H(.012),cheek=H(.018),legs=H(.003))),
 sleek=dict(fur='smooth',vol=dict(body=H(.004),ruff=H(.005),cheek=H(.004))),
 plush=dict(fur='short',vol=dict(body=H(.026,.036,620,.62,.10),ruff=H(.034,.040,300,.62,.10),chest=H(.032,.040,110,.62,.10),belly=H(.022,.036,90,.4,.3),breech=H(.024,.036,130,.62,.10),tail=H(.028,.036,190,.7,.05),cheek=H(.050,.040,190,.62,.10),legs=H(.011),crown=H(.011,.026,70,.55,.10))),
 semi=dict(fur='medium',vol=dict(body=H(.030,.10,260,.32,.5),ruff=H(.058,.14,320,.38,.5),chest=H(.042,.14,120),belly=H(.045,.14,170,.15,.9),breech=H(.050,.15,190,.35,.6),tail=H(.062,.20,320,.55,.25),legs=H(.006),cheek=H(.030,.08,90,.4,.4))),
 persian=dict(fur='long',vol=dict(body=H(.060,.15,400,.36,.6),ruff=H(.100,.19,460,.42,.5),chest=H(.070,.18,150),belly=H(.060,.16,200,.15,.9),breech=H(.060,.16,190,.35,.6),tail=H(.085,.20,330,.6,.15),legs=H(.026,.08,180,.35,.6),feet=H(.010,.04,40),cheek=H(.060,.11,170,.42,.4),crown=H(.014,.05,40))),
 rex=dict(fur='curly',vol=dict(body=H(.006),ruff=H(.006),tail=H(.004))),
 rexlong=dict(fur='curly',vol=dict(body=H(.034,.08,320,.45,.3),ruff=H(.060,.09,300,.45,.3),chest=H(.044,.09,100),belly=H(.034,.09,110),breech=H(.040,.09,130),tail=H(.044,.11,230,.6,.2),legs=H(.014,.05,90),cheek=H(.036,.07,110),ears=H(.0,.04,30,.6,.0,1))))
for k_ in ('powder','poodle','curly'):      # scissored and curled coats have a soft round outline: only short, flat tufts
    for r_,c_ in COAT[k_]['vol'].items():
        if r_ not in('ears','pom') and c_[1]>0: COAT[k_]['vol'][r_]=(c_[0],min(c_[1],.040),c_[2],.24,.15)+c_[5:]
def coat(name,length=1.,**extra):
    """a kind of coat with all lengths scaled, and single regions changed: extra = region:(factor of thickness, factor of length)"""
    c=COAT[name]; V={}
    for k,(vol,L,n,*r) in c['vol'].items(): 
        if len(extra.get(k,()))>2: V[k]=H(*extra[k]); continue
        a,b=extra.get(k,(1.,1.)); V[k]=(vol*a*length,L*b*length**.8,int(n*(1 if b>0 else 0)),*r)
    for k,x in extra.items():
        if k not in V and len(x)>2: V[k]=H(*x)          # a factor for a region this coat does not have changes nothing
    return dict(c,vol=V)

"""Every cat breed as numbers. Source of the list: the main table of Wikipedia's "List of cat breeds".
C(name, build, height at the withers in cm, coat, colours, eye, **changes to the build); capitals are body numbers (see body.py), L = length of the coat."""
B={}
# ---------------------------------------------------------------- builds: differences from the average cat
A=dict(
 std=dict(),
 cobby=dict(BL=1.1,LEG=0.42,CW=0.18,WW=0.172,HW=0.172,BONE=1.08,PAW=1.14,NL=0.1,NT=1.06,HL=.41,MZ=.19,SW=1.10,CHK=.6,EL=.36,EW=.39,TL=.82,TT=.046),
 persian=dict(BL=1.08,LEG=0.39,CW=.185,WW=.170,HW=.172,BONE=1.2,PAW=1.15,NL=0.09,NT=1.1,HL=.43,MZ=.10,SW=1.14,DOME=.8,STOP=1.,LIFT=.10,NBACK=.03,CHK=.8,EL=.29,EW=.33,ER=.126,EX=.232,TL=.68,TT=.048,EOPEN=(60,42,-38),ETILT=-6.),
 foreign=dict(TUCK=.038,BL=1.21,LEG=0.475,CW=0.146,WW=0.13,HW=0.138,BONE=0.88,PAW=0.95,NL=0.15,NA=58.,NT=0.92,HL=.385,MZ=.27,SW=.94,CHK=.15,EL=.47,EW=.45,TL=1.0,TT=.032,ETILT=-20.),
 orient=dict(TUCK=.050,BL=1.26,LEG=0.49,CW=0.140,WW=0.120,HW=0.130,BONE=0.88,PAW=0.98,NL=0.18,NA=61.,NT=0.86,HL=.415,MZ=.31,SW=.84,CHK=0.,STOP=0.,MW=.86,EL=.50,EW=.47,TL=1.08,TT=.029,ETILT=-26.,EOPEN=(60,28,-26),EX=.226),
 forest=dict(BL=1.22,LEG=0.44,CW=.160,WW=0.158,HW=0.165,BONE=1.08,PAW=1.15,NL=0.14,NT=1.08,HL=.385,MZ=.26,SW=1.02,CHK=.35,EL=.43,EW=.42,TL=1.02,TT=.044),
 wild=dict(BL=1.24,LEG=0.48,CW=0.158,WW=0.138,HW=0.152,BONE=1.0,PAW=1.06,MUS=.5,NL=0.16,NA=52.,NT=1.02,HL=.365,MZ=.28,SW=.96,CHK=.2,EL=.40,EW=.40,TL=.86,TT=.040),
 dwarf=dict(BL=1.55,LEG=.345,CW=.195,WW=.175,HW=.180,BONE=1.16,PAW=1.28,NL=0.16,NT=1.06,HL=.53,MZ=.21,SW=1.04,CHK=.4,EL=.40,EW=.41,TL=1.20,TT=.052,FW=.110,RW=.115),
 rex=dict(BL=1.2,LEG=0.485,CW=0.144,WW=0.122,HW=0.134,TUCK=.06,BONE=0.84,PAW=0.93,NL=0.17,NA=59.,NT=0.86,HL=.385,MZ=.26,SW=.92,CHK=.2,EL=.58,EW=.52,TL=1.06,TT=.024,EOPEN=(61,33,-31)))
def C(name,build,cm,hair,coat,eye='gold',**k):
    num=dict(A[build]); br=dict(kind='cat',title=name,hair=hair,height=cm/100,coat=coat,eye=eye,build=build,nose='pink')
    for q,v in k.items():
        if q.isupper(): num[q]=v
        else: br[dict(hx='hairx').get(q,q)]=v
    if 'L' in num: br['length']=num.pop('L')
    br['num']=num; assert name not in B,name; br['seed']=len(B)*3+2; B[name]=br
W='white'; K='black'
BOBT=dict(TAIL='bob',TL=.16,TT=.040); CURL=dict(EAR='curl'); FOLD=dict(EAR='fold',EL=.46,EW=.42,drawn=dict(EL=.60,EW=.50))
# ---------------------------------------------------------------- colour recipes
def T(kind='mackerel',base=(168,140,106),c=K,tk='brown',k=.9,p='ivory'): return [('solid',base)]+([('ticking',tk)] if tk else [])+[('tabby',c,kind,k)]+([('catpale',p)] if p else [])
def SIL(kind='classic',k=.92): return [('solid','silver'),('ticking','charcoal',.35),('tabby',K,kind,k),('catpale','snow')]
def RED(kind='mackerel'): return [('solid','apricot'),('ticking','orange',.4),('tabby','fox',kind,.85),('catpale','cream')]
def TICK(base='ruddy',c='seal',p='tan',k=.7): return [('solid',base),('ticking',c,k),('tabby',c,'ticked',.75),('pale',p,.5),('catpale','cream',.5)]
def PT(c='seal',b='ivory',k=1.): return [('solid',b),('points',c,k)]
def MIT(c='seal',b='ivory',bl=0): return [('solid',b),('points',c),('socks',W,*((.12,1.,.22) if not bl else (.36,1.,.36)))]+([('blaze',W,.09),('muzzle',W),('chest',W)] if bl else [])
def BI(c=K,amt=.5,s=0,bl=.09): return [('solid',W),('patches',c,amt,1.6,1.,1,s)]+([('blaze',W,bl),('muzzle',W)] if bl else [])
def TUX(c=K): return [('solid',c),('chest',W),('socks',W,.12,1.,.18),('blaze',W,.045),('muzzle',W)]
def TOR(c=K,r='orange',a=.45): return [('solid',c),('tortie',r,a)]
def CAL(s=2): return [('solid',W),('patches','orange',.42,1.6,1.,1,s),('patches',K,.24,1.8,1.,1,s+5),('muzzle',W)]
def TW(kind='mackerel',**k): return T(kind,**k)+[('chest',W),('socks',W,.13,1.,.20),('muzzle',W),('blaze',W,.05)]
def SHELL(b='snow',c='charcoal',k=.4): return [('solid',b),('ticking',c,k),('dark',c,.30),('catpale','snow',.8)]
def S(c,p=None,k=.4): return [('solid',c)]+([('pale',p,k)] if p else [])
DK=dict(nose='slate'); BL_=dict(nose='slate',lips='slate')
# ================================================================ A
C('Abyssinian','foreign',26,'catshort',TICK(),'gold',EL=.52,EW=.50,nose='brick')
C('Aegean','std',25,'semi',BI((122,108,92),.45,1)+[('tabby',K,'mackerel',.35)],'green',L=.45)
C('American Bobtail','cobby',28,'semi',T('classic'),'gold',L=.62,BONE=1.05,LEG=.48,MZ=.22,EL=.40,**BOBT,nose='brick')
C('American Curl','foreign',25,'semi',S('cream','ivory')+[('tabby','apricot','mackerel',.55)],'gold',L=.50,EL=.42,EW=.44,**CURL)
C('American Shorthair','cobby',26,'catshort',SIL('classic'),'green',LEG=.485,CW=.160,MZ=.22,EL=.38,nose='brick')
C('American Wirehair','cobby',26,'rex',TW('classic'),'gold',LEG=.48,CW=.160,MZ=.22,EL=.38,L=1.6)
C("Aphrodite's Giant",'forest',30,'catshort',T('mackerel',(182,152,116)),'green',EL=.42,LEG=.51,L=1.3,nose='brick')
C('Arabian Mau','std',27,'catshort',[('solid','sand'),('tabby','brown','mackerel',.75),('catpale',)],'green',LEG=.53,EL=.50,nose='brick')
C('Asian','std',25,'sleek',[('solid','lilac'),('ticking','slate',.35),('catpale','ivory',.6)],'gold',CW=.150,MZ=.21,CHK=.4)
C('Australian Mist','std',25,'catshort',[('solid','cream'),('ticking','brown',.3),('tabby','brown','spotted',.85),('catpale','ivory')],'green',MZ=.22,CHK=.4)
# ================================================================ B
C('Balinese','orient',26,'semi',PT('seal'),'blue',L=.42,MZ=.27,EL=.50,hx=dict(tail=(1.5,1.3),ruff=(.5,.6),cheek=(.2,.4)),**BL_)
C('Bambino','dwarf',17,'bare',[('solid','pink'),('patches','greyskin',.40,1.7,.9)],'blue',EL=.52,EW=.50,WR=.4,whiskers=.35)
C('Bengal','wild',30,'sleek',[('solid','apricot'),('ticking','tan',.4),('tabby','seal','rosette',.95),('catpale','ivory')],'green',nose='brick')
C('Birman','forest',27,'semi',MIT('seal','ivory'),'blue',L=.80,LEG=.465,SW=1.08,MZ=.21,EL=.36,**DK)
C('Bombay','cobby',26,'sleek',S('jet'),'copper',LEG=.49,CW=.158,WW=.135,HW=.142,nose=K,lips=K)
C('Brazilian Shorthair','std',26,'catshort',TW('mackerel'),'green',LEG=.51)
C('British Longhair','cobby',27,'persian',S('blue'),'copper',L=.62,MZ=.17,EL=.31,EW=.35,DOME=.4,nose='slate')
C('British Shorthair','cobby',28,'plush',S('blue'),'copper',CW=.190,WW=.176,HW=.176,NL=.08,SW=1.20,MZ=.17,CHK=1.,EL=.27,EW=.36,EA=8,DOME=.4,nose='slate',EOPEN=(60,38,-35))
C('Burmese','cobby',25,'sleek',S('seal','brown'),'gold',LEG=.495,CW=.158,WW=.132,HW=.140,MZ=.18,DOME=.35,nose='seal',lips='seal')
C('Burmilla','cobby',25,'catshort',SHELL('snow','slate',.55),'green',LEG=.495,CW=.155,WW=.132,HW=.140,MZ=.20,nose='brick')
# ================================================================ C
C('California Spangled','wild',28,'catshort',T('spotted',(196,160,116),'seal','brown',.95),'gold',nose='brick')
C('Caracat','wild',38,'catshort',[('solid','fox'),('ticking','brown',.4),('pale','cream',.6),('catpale','ivory')],'green',LEG=.56,EL=.56,EW=.42,TL=.62,BONE=.95,hx=dict(ears=(0,0)),nose='brick')
C('Chantilly-Tiffany','std',25,'semi',S('choc','brown'),'gold',L=.72,nose='liver')
C('Chartreux','cobby',28,'plush',S('blue'),'copper',L=.75,CW=.178,LEG=.475,MZ=.21,BONE=.85,EL=.37,nose='slate')
C('Chausie','wild',36,'catshort',TICK('tan','charcoal','sand'),'yellow',LEG=.555,EL=.48,EW=.42,TL=.70,nose='brick')
C('Colorpoint Shorthair','orient',26,'sleek',PT('fox','snow'),'blue')
C('Cornish Rex','rex',26,'rex',BI(K,.42,3),'gold',ARCH=.045,TUCK=.10,MZ=.31,SW=.84,EL=.64,EW=.52,LEG=.55,NT=.72)
C('Cymric','cobby',26,'semi',T('classic'),'copper',L=.85,BL=1.06,TAIL='bob',TL=.045,TT=.030,nose='brick')
# ================================================================ D - E
C('Devon Rex','rex',25,'rex',S('cinnamon','tan'),'gold',EL=.62,EW=.62,HL=.40,MZ=.18,SW=1.02,ELOW=.05,ER=.146,DOME=.3,STOP=.7,L=1.1)
C('Donskoy','rex',26,'bare',[('solid','greyskin'),('chest','pink',.4)],'green',LEG=.51,CW=.146,WW=.125,WR=.6,whiskers=.4)
C('Dragon Li','std',27,'catshort',T('mackerel',(160,128,90),'seal','charcoal',.8),'yellow',CW=.152,nose='brick')
C('Dwelf','dwarf',16,'bare',[('solid','pink'),('patches','greyskin',.22,1.8,.8)],'aqua',WR=.5,EL=.46,EW=.48,whiskers=.3,**CURL)
C('Egyptian Mau','foreign',26,'catshort',[('solid','silver'),('ticking','charcoal',.3),('tabby',K,'spotted',.95),('catpale','snow')],'green',MUS=.4,EL=.44,nose='brick')
C('European Shorthair','std',27,'catshort',T('classic',(172,146,112)),'green',CW=.152,CHK=.45,nose='brick')
C('Exotic Shorthair','persian',26,'plush',RED('classic'),'copper',L=1.05)
# ================================================================ F - J
C('Foldex','persian',26,'plush',BI('slate',.5,4),'copper',MZ=.14,**FOLD)
C('Foreign White','orient',26,'sleek',S('snow'),'blue')
C('German Rex','std',25,'rex',S(K),'green',EL=.44,nose=K)
C('Havana Brown','foreign',26,'sleek',S('choc'),'green',nose='liver',lips='liver',MZ=.30)
C('Highlander','cobby',29,'semi',T('spotted',(178,146,106),'seal'),'gold',L=.42,LEG=.50,MZ=.24,BONE=1.05,EL=.40,EW=.42,**CURL,**BOBT)
C('Himalayan','persian',26,'persian',PT('seal','cream'),'blue',nose='slate')
C('Jianzhou cat','std',26,'catshort',S('snow'),'yellow')
C('Japanese Bobtail','foreign',25,'catshort',CAL(2),'gold',TAIL='bob',TL=.13,TT=.036,EL=.46,LEG=.535,hx=dict(tail=(.030,.085,190,.75,.15)))
C('Javanese','orient',26,'semi',PT('lilac','snow'),'blue',L=.40,MZ=.28,hx=dict(tail=(1.5,1.3),ruff=(.5,.6),cheek=(.2,.4)))
# ================================================================ K
C('Kanaani','foreign',29,'catshort',T('spotted',(206,176,136),'brown','tan',.9),'green',LEG=.535,EL=.48,nose='brick')
C('Karelian Bobtail','std',25,'semi',TUX('slate'),'green',L=.60,**BOBT)
C('Khao Manee','foreign',26,'sleek',S('snow'),('blue','gold'),CW=.142,CHK=.3)
C('Kinkalow','dwarf',17,'catshort',TW('classic'),'gold',**CURL)
C('Korat','std',25,'sleek',S('blue','steel'),'green',EL=.46,CW=.150,SW=1.0,EOPEN=(60,37,-34),nose='slate',lips='slate')
C('Korean Bobtail','std',26,'catshort',RED('mackerel'),'gold',**BOBT)
C('Korn Ja','foreign',23,'sleek',S('jet'),'yellow',nose=K,lips=K)
C('Kurilian Bobtail','cobby',27,'semi',T('mackerel',(172,140,104)),'gold',L=.62,LEG=.485,MZ=.22,**BOBT,nose='brick')
# ================================================================ L - M
C('Lambkin','dwarf',17,'rexlong',S('snow'),'blue',L=.62)
C('LaPerm','foreign',25,'rexlong',TOR('choc','apricot',.4),'gold',L=.90,EL=.45)
C('Lykoi','foreign',25,'catshort',[('solid',K),('lykoi','silver',.34)],'gold',EL=.52,nose='greyskin',lips='greyskin',hx=dict(body=(.5,1.),cheek=(.2,1.)))
C('Maine Coon','forest',35,'semi',T('classic',(166,132,94)),'gold',L=1.18,HL=.435,MZ=.32,MW=1.30,EL=.38,EW=.42,TL=1.12,BONE=1.05,PAW=1.25,LEG=.47,drawn=dict(MW=1.16),hx=dict(tail=(1.4,1.15),ears=(.0,.075,16,.35,.0,1)),nose='brick')
C('Manx','cobby',27,'catshort',S('charcoal'),'copper',BL=1.04,LEG=.47,TAIL='bob',TL=.035,TT=.028,L=1.6,nose=K)
C('Mekong Bobtail','foreign',26,'sleek',PT('seal'),'blue',TAIL='bob',TL=.20,TT=.030,EL=.46,**BL_)
C('Minskin','dwarf',17,'bare',[('solid','skin'),('points','seal',.85)],'blue',WR=.4,EL=.50,EW=.50,whiskers=.4)
C('Minuet','dwarf',18,'persian',S('cream','ivory')+[('tabby','apricot','mackerel',.4)],'copper',L=.62,MZ=.14,DOME=.5,STOP=.7,EL=.32,EW=.36,ER=.142)
C('Munchkin','dwarf',18,'catshort',T('mackerel'),'gold',nose='brick')
# ================================================================ N - O
C('Nebelung','foreign',26,'semi',S('steel','silver'),'green',L=.80,MZ=.28,nose='slate')
C('Neva Masquerade','forest',30,'semi',PT('seal','ivory')+[('tabby','seal','mackerel',.25)],'blue',L=1.1,SW=1.08,MZ=.23,EL=.38,nose='slate')
C('Norwegian Forest cat','forest',32,'semi',TW('mackerel',base=(156,128,96)),'green',L=1.15,MZ=.29,STOP=0.,LEG=.505,EL=.42,hx=dict(ears=(.0,.065,14,.35,.0,1),ruff=(1.2,1.1)))
C('Ocicat','wild',28,'catshort',T('spotted',(204,168,122),'seal','tan',.95),'gold',nose='brick')
C('Ojos Azules','std',25,'catshort',TOR(K,'orange',.4)+[('chest',W),('socks',W,.10)],'blue')
C('Oriental Bicolour','orient',26,'sleek',BI('seal',.46,2),'green')
C('Oriental Longhair','orient',26,'semi',S('cinnamon','tan'),'green',L=.40,MZ=.28,hx=dict(tail=(1.5,1.3),ruff=(.5,.6),cheek=(.2,.4)),nose='brick')
C('Oriental Shorthair','orient',26,'sleek',S('jet'),'green',nose=K,lips=K,EL=.60,EW=.54)
# ================================================================ P - R
C('Modern Persian','persian',26,'persian',S('snow'),'copper',L=1.05)
C('Traditional Persian','persian',27,'persian',SHELL('silver','charcoal',.4),'green',L=.95,MZ=.19,LIFT=.02,STOP=.6,DOME=.5,EL=.32,EOPEN=(60,37,-34),nose='brick')
C('Peterbald','orient',26,'bare',[('solid','greyskin'),('dark','darkskin',.4)],'green',WR=.35,EL=.62,EW=.54,TL=1.15,whiskers=.35)
C('Pixie-bob','cobby',29,'semi',T('spotted',(170,136,98),'seal','brown',.8),'gold',L=.36,LEG=.50,MZ=.27,BONE=1.08,PAW=1.15,EL=.40,**BOBT,hx=dict(cheek=(1.8,1.3)),nose='brick')
C('Ragamuffin','forest',30,'persian',BI('steel',.52,3),'green',L=.72,CW=.172,WW=.158,SW=1.10,MZ=.19,CHK=.6,EL=.36)
C('Ragdoll','forest',31,'semi',MIT((116,92,80),'ivory',1),'blue',L=1.0,CW=.170,WW=.152,SW=1.10,MZ=.21,CHK=.5,EL=.37)
C('Raas','std',28,'sleek',S('slate','steel'),'yellow',SW=.98,MZ=.27,nose='slate',lips='slate')
C('Russian Blue','foreign',26,'catshort',S('steel','silver'),'green',L=1.4,EL=.46,CHK=.25,nose='slate')
C('Russian White','foreign',26,'catshort',S('snow'),'green',L=1.4,EL=.46,CHK=.25)
C('Russian Black','foreign',26,'catshort',S(K),'green',L=1.4,EL=.46,CHK=.25,nose=K)
C('Russian Tabby','foreign',26,'catshort',T('mackerel',(150,138,124),K,'charcoal'),'green',L=1.4,EL=.46,CHK=.25,nose='brick')
# ================================================================ S
C('Sam Sawet','std',25,'sleek',S('jet','charcoal'),'yellow',nose=K,lips=K)
C('Savannah','wild',40,'sleek',T('spotted',(214,176,126),K,'tan',.98),'gold',LEG=.575,NL=.24,NA=46.,HL=.335,EL=.60,EW=.50,TL=.66,CW=.138,WW=.110,nose='brick')
C('Scottish Fold','cobby',26,'plush',T('classic',(150,146,140),'charcoal','slate',.8,'snow'),'copper',MZ=.17,CHK=.8,SW=1.14,EOPEN=(60,40,-37),**FOLD)
C('Selkirk Rex','cobby',28,'rexlong',S('cream','ivory'),'copper',L=1.0,MZ=.17,CHK=.8,DOME=.4,EL=.31,EW=.35)
C('Serengeti','wild',30,'sleek',T('spotted',(220,184,134),K,'tan',.98),'green',LEG=.565,NL=.27,EL=.56,EW=.50,WW=.110,nose='brick')
C('Siamese','orient',26,'sleek',PT((94,66,54)),('sapphire','sapphire'),nose='slate',lips=(58,42,38),EL=.43,EW=.44,drawn=dict(EL=.50,EW=.47))
C('Siberian','forest',32,'semi',T('mackerel',(150,122,92)),'gold',L=1.15,CW=.170,WW=.155,SW=1.10,MZ=.23,CHK=.5,EL=.36,hx=dict(ears=(.0,.055,12,.35,.0,1),ruff=(1.3,1.1)),nose='brick')
C('Singapura','std',21,'sleek',[('solid','beige'),('ticking','brown',.65),('tabby','seal','ticked',.6),('catpale','ivory')],'hazel',EL=.50,EW=.50,EOPEN=(61,38,-35),nose='brick')
C('Snowshoe','foreign',27,'catshort',MIT('seal','cream',1),'blue',EL=.44)
C('Sokoke','foreign',27,'sleek',T('classic',(160,122,80),'seal','brown',.92),'yellow',LEG=.54,nose='brick')
C('Somali','foreign',26,'semi',TICK('ruddy','seal','tan'),'gold',L=.72,EL=.52,EW=.50,hx=dict(tail=(1.4,1.15),body=(.6,.7)),nose='brick')
C('Sphynx','rex',26,'bare',[('solid',(236,196,172)),('chest','pink',.4)],'aqua',nose='brick',folds=1.7,LEG=.50,CW=.156,WW=.168,HW=.146,TUCK=-.004,NT=.98,TT=.030,WR=1.,EL=.62,EW=.60,CHK=.5,MZ=.21,whiskers=.0)
C('Suphalak','std',25,'sleek',S('mahogany','rust'),'gold',nose='brick',lips='liver')
# ================================================================ T
C('Thai','std',25,'catshort',PT('seal'),'blue',CHK=.4,EL=.42,**BL_)
C('Thai Blue Point','std',25,'catshort',PT('blue','snow'),'blue',CHK=.4,EL=.42,nose='slate')
C('Thai Lilac','std',25,'sleek',S('lilac'),'green',EL=.46,nose='lilac')
C('Thai Lilac Point','std',25,'catshort',PT('lilac','snow'),'ice',CHK=.4,EL=.42)
C('Tiffanie','cobby',25,'semi',S('lilac','ivory'),'gold',L=.70,LEG=.49,CW=.156,WW=.138,MZ=.19)
C('Tonkinese','std',25,'sleek',[('solid','beige'),('dark','brown',.35),('points','seal',.9)],'aqua',nose='seal',MZ=.24)
C('Toybob','cobby',17,'catshort',PT('seal','cream'),'blue',HL=.45,MZ=.17,DOME=.4,ER=.142,**BOBT,nose='seal')
C('Toyger','wild',28,'sleek',[('solid','orange'),('ticking','fox',.3),('tabby',K,'toyger',.98),('catpale','snow',.95)],'gold',LEG=.495,MZ=.30,MW=1.14,EL=.34,EW=.38,nose='brick')
C('Turkish Angora','foreign',26,'semi',S('snow'),('blue','gold'),L=.70,EL=.50,hx=dict(tail=(1.4,1.2),body=(.6,.7)))
C('Turkish Van','forest',31,'semi',[('solid','snow'),('van','fox')],'gold',L=.75,MZ=.27,EL=.42,LEG=.505,hx=dict(tail=(1.4,1.1)))
# ================================================================ U - Y
C('Ukrainian Levkoy','orient',26,'bare',S('greyskin','lilac'),'aqua',MZ=.29,WR=.6,STOP=.5,EAR='fold',EL=.62,EW=.50,EH=.095,whiskers=.35)
C('Van cat','forest',31,'semi',S('snow'),('gold','blue'),L=.72,MZ=.27,EL=.42,LEG=.505,hx=dict(tail=(1.4,1.1)))
C('York Chocolate','foreign',27,'semi',S('choc','brown'),'hazel',L=.70,nose='liver',lips='liver')
del W,K

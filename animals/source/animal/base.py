"""Relaxed cage of an animal, cached until its source changes."""
import importlib,hashlib,os,pickle,glob
from .cage import relax
W=os.environ.get('ANIMAL_WORK') or os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','work')
def get(name,rounds=30):
    os.makedirs(W,exist_ok=True); d=os.path.dirname(os.path.abspath(__file__)); h=hashlib.md5(str(rounds).encode())
    for f in ('shape','cage','parts',name): h.update(open(os.path.join(d,f+'.py'),'rb').read())
    p=os.path.join(W,name+'_cage.pkl')
    if os.path.exists(p):
        k,r=pickle.load(open(p,'rb'))
        if k==h.hexdigest(): return r
    m=importlib.import_module('animal.'+name); pr=m.shape().pack(); M=m.cage(pr); r=(pr,M,relax(M,pr,rounds)); pickle.dump((h.hexdigest(),r),open(p,'wb')); return r

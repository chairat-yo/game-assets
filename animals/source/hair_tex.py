"""paints the hair card sheet: name"""
import sys
from animal import model,paint,base
from animal.hair import strands
import importlib
n=sys.argv[sys.argv.index('--')+1]; sk=importlib.import_module('animal.'+n+'_skin')
if hasattr(sk,'HAIR'): paint.write(f'{base.W}/{n}_tex/Hair.png',strands(1024,sk.HAIR),6); print('hair sheet',n)
else: print('hair: none on',n)

"""Fills the shared cache once, so that builds running side by side only read it. Usage: ./py.sh warm.py [size]"""
import sys
from pets import fields as F
for k in ('dog','cat'): F.maps(k,1024); F.maps(k,int(sys.argv[1]) if len(sys.argv)>1 else 2048)

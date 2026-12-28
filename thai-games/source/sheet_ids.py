"""run.py sheet_ids.py out.png cols ids"""
import sys, time
from tg.core import *
from tg import assemble
O = [assemble.make(i) for i in sys.argv[3].split(',')]; assemble.sheet(O, sys.argv[1], int(sys.argv[2]), 1700); print('ok')

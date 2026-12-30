"""the court of Doi Suthep: floor of star tiles and the cloister with its small orange glazed tiles; normal and horror"""
import numpy as np, math
from .geo import *
from .assets import asset, REG, NEO
from .a_ground import court, courtS, GR
from . import b_old as BO, b_temple3 as BT
@asset('Ground_TempleTile', GR, 'ลานกระเบื้องเคลือบ วัดพระธาตุดอยสุเทพ 4 x 4 เมตร')
def suthfloor(st):
    """court of Doi Suthep (photo ds_base): glazed ochre-orange tiles with a star flower, dark grey joints 40 cm apart; repeats every 4 m, top at z 0"""
    return courtS(st, 0) if st.k == 'S' else court(st, 'startile', 0)
_cl = REG['TempleCloister']['fn']
@asset('DoiSuthep_Cloister', 'Doi Suthep', 'ระเบียงคดวัดพระธาตุดอยสุเทพ ช่วง 4 เมตร', nbox=8)
def suthcloister(st):
    """TempleCloister (same size, same origin, 4 m along x) under the small orange glazed tiles of Doi Suthep, with a white ridge. Stylish: the cloister of the kit"""
    if st.k == 'S': return NEO['TempleCloister'](st)      # looked up here: the stylish designs load after this file
    keep = BO.rtiles
    def new(st_, cv, y0, y1, seed=0, **k): return BT.glazed(st_, cv, y0, y1, seed)
    BO.rtiles = new
    try: return _cl(st)
    finally: BO.rtiles = keep

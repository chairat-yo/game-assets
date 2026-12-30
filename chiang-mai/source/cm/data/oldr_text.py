"""Raised words for cm/b_old.py (name plates of the old city). Same two steps as city_text.py, whose functions it borrows:
  python cm/data/oldr_text.py draw     (system Python with Pillow)   ./py.sh cm/data/oldr_text.py trace   (Blender Python with numpy) -> cm/data/oldr_text.npz"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import city_text as Q
WORDS = dict(thaphae='ประตูท่าแพ', thaphaeen='THA PHAE GATE', saenpung='ประตูแสนปุง', saenpungen='SAEN PUNG GATE', changphueak='ประตูช้างเผือก', changphueaken='CHANG PHUEAK GATE', cmgate='ประตูเชียงใหม่', cmgateen='CHIANG MAI GATE', suandok='ประตูสวนดอก', suandoken='SUAN DOK GATE', siphum='แจ่งศรีภูมิ', siphumen='SI PHUM CORNER', kings='อนุสาวรีย์สามกษัตริย์', ngam='พญางำเมือง', mangrai='พญามังราย', ruang='พญาร่วง', arts='หอศิลปวัฒนธรรมเมืองเชียงใหม่')
def draw():
    from PIL import Image, ImageDraw, ImageFont
    for k, t in WORDS.items():
        f = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if t.isascii() else Q.B, 220); l, tp, r, b = Q.box_(t, f); im = Image.new('L', (r - l + 24, 420)); Q.put(ImageDraw.Draw(im), (12 - l, 290), t, 255, f); im.save(f'{Q.WORK}/oldr_t_{k}.pgm')
def trace():
    import numpy as np
    d = {}
    for k in WORDS:
        a = Q.pgm(f'{Q.WORK}/oldr_t_{k}.pgm'); L = [Q.simp(P, 1.4) for P in Q.loops(a) if len(P) > 6]; T = Q.fill(L); w = a.shape[1] / 2; f = lambda P: (P - [w, 291]) * [1, -1] / 128.; d[k + '_t'] = f(T).astype(np.float32); d[k + '_n'] = np.array([len(P) for P in L]); d[k + '_l'] = f(np.concatenate(L)).astype(np.float32); print(k, len(T), d[k + '_l'].min(0).round(2), d[k + '_l'].max(0).round(2))
    np.savez_compressed(f'{HERE}/oldr_text.npz', **d)
if __name__ == '__main__': dict(draw=draw, trace=trace)[sys.argv[1]]()

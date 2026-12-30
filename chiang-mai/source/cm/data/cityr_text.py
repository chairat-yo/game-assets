"""More raised words for cm/b_city.py (rebuilt city). Same two steps as city_text.py, whose functions it borrows:
  python cm/data/cityr_text.py draw     (system Python with Pillow)   ./py.sh cm/data/cityr_text.py trace   (Blender Python with numpy) -> cm/data/cityr_text.npz"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import city_text as Q
WORDS = dict(cmuthr='มหาวิทยาลัยเชียงใหม่', cmuenr='C H I A N G   M A I   U N I V E R S I T Y', w1='ห้าง', w2='ขาย', w3='ทอง', w4='ล้าน', w5='นา', n1='1', n2='2', n3='3', n4='4', n5='5', n6='6', n7='7', n8='8', n9='9', n10='10', n11='11', n12='12', sathamen='SALA DHAM', office='สำนักงานมหาวิทยาลัย', officeen='OFFICE OF THE UNIVERSITY', stationth='สถานีรถไฟเชียงใหม่', stationen='CHIANGMAI RAILWAY STATION', cmgothic='Chiang Mai', railw='การรถไฟ', soldout='ขายหมดแล้ว', roti='โรตี', noodle='ก๋วยเตี๋ยว', timber='ค้าไม้', film='วันนี้ฉาย', theatre='THEATRE', tours='TOURS', dental='คลินิกทันตกรรม', condo='CONDO', leaf='ใบเมี่ยง', nimmanth='นิมมานเหมินท์', cmuth='มหาวิทยาลัยเชียงใหม่', ironth='สะพานเหล็ก', benz91='91', benz95='95', dieselb='B7', selfserve='เติมลมฟรี', sujin='สุจิณฺโณ', bsujin='อาคาร', trauma='ศูนย์อุบัติเหตุ', traumaen='TRAUMA CENTER', sriphat='อาคารศรีพัฒน์', hospfull='โรงพยาบาลมหาราชนครเชียงใหม่',
    luang='กาดหลวง', human='คณะมนุษยศาสตร์', humanen='FACULTY OF HUMANITIES', satham='ศาลาธรรม', satien='CHIANG MAI', cmai='เชียงใหม่', angkaew='อ่างแก้ว', nawarat='นวรัฐ', y2466='พ.ศ. ๒๔๖๖', kad='กาดสวนแก้ว', parking='ที่จอดรถ', park='P', cinema2='ภาพยนตร์', sale='SALE', closed='ปิดให้บริการ', nightb='ไนท์บาซาร์', thaisilk='ผ้าไหมไทย', watergate='ประตูน้ำ', oil='น้ำมัน', food='FOOD CENTER', nimman='นิมมาน', one='ONE',
    waroros='WAROROS MARKET', hangthong='ห้างทองล้านนา', thongdee='ทองดีเชียงใหม่', buysell='รับซื้อ ขาย ทองรูปพรรณ', welcome='ยินดีต้อนรับ', mahakad='มหากาด', scienceth='หอดูดาว', faculty='คณะ', lib='ห้องสมุด', studio='กาแฟ คั่วเอง', craft='หัตถกรรม', wood='ไม้แปรรูป', woodth='เฟอร์นิเจอร์ไม้สัก', silver='เครื่องเงินวัวลาย', self='SELF SERVICE', diesel='ดีเซล', benz='เบนซิน 91', exit='ทางออก', way='ทางเข้า')
FONT = dict(cmuthr='C:/Windows/Fonts/upceb.ttf', cmuenr='C:/Windows/Fonts/upceb.ttf', sujin='C:/Windows/Fonts/angsana.ttc', bsujin='C:/Windows/Fonts/angsana.ttc')
def draw():
    from PIL import Image, ImageDraw, ImageFont
    for k, t in WORDS.items():
        f = ImageFont.truetype(FONT.get(k, Q.B), 220 if k not in FONT else 330, index=1 if FONT.get(k, '').endswith('.ttc') else 0); l, tp, r, b = Q.box_(t, f); im = Image.new('L', (r - l + 24, 420)); Q.put(ImageDraw.Draw(im), (12 - l, 290), t, 255, f); im.save(f'{Q.WORK}/cityr_t_{k}.pgm')
def trace():
    import numpy as np
    d = {}
    for k in WORDS:
        a = Q.pgm(f'{Q.WORK}/cityr_t_{k}.pgm'); L = [Q.simp(P, 1.1) for P in Q.loops(a) if len(P) > 6]; T = Q.fill(L); w = a.shape[1] / 2; f = lambda P: (P - [w, 291]) * [1, -1] / 128.; d[k + '_t'] = f(T).astype(np.float32); d[k + '_n'] = np.array([len(P) for P in L]); d[k + '_l'] = f(np.concatenate(L)).astype(np.float32); print(k, len(T), d[k + '_l'].min(0).round(2), d[k + '_l'].max(0).round(2))
    np.savez_compressed(f'{HERE}/cityr_text.npz', **d)
if __name__ == '__main__': dict(draw=draw, trace=trace)[sys.argv[1]]()

"""PNG strips from horizon.py -> small webp files for the viewer"""
import sys; from PIL import Image,ImageFilter
a,b=sys.argv[1:3]; c=Image.open(a+'_0.png').convert('RGBA'); n=Image.open(a+'_1.png').convert('RGBA'); al=c.getchannel('A')
def bleed(im):
    """push colours into the empty part, so that the edge does not pick up black"""
    r=im.copy(); m=al.point(lambda v:255 if v>200 else 0); base=Image.composite(im.convert('RGB'),Image.new('RGB',im.size),m); o=base.copy(); mk=m.copy()
    for k in (1,2,4,8,16):
        bb=base.filter(ImageFilter.BoxBlur(k)); mm=m.filter(ImageFilter.BoxBlur(k)); px=[Image.merge('RGB',[Image.eval(ch,lambda v:v) for ch in bb.split()])]
        from PIL import ImageChops,ImageMath
        ch=[ImageMath.unsafe_eval('convert(min(a*255/max(b,1),255),"L")',a=x,b=mm) for x in bb.split()]; f=Image.merge('RGB',ch); hole=ImageChops.multiply(ImageChops.invert(mk),mm.point(lambda v:255 if v>2 else 0)); o.paste(f,mask=hole); mk=ImageChops.lighter(mk,hole)
    return o
o=bleed(c); o.putalpha(al); o.save(b+'/horizon.webp',quality=86,alpha_quality=100,method=6,exact=True); bleed(n).save(b+'/horizon_n.webp',quality=84,method=6); print(o.size)

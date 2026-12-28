"""Image encoding with OpenImageIO, which comes with Blender's Python."""
import numpy as np,os,tempfile
def lin(c): c=np.asarray(c,np.float32)/255; return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4).astype(np.float32)
_L=None
def srgb8(a):
    """linear 0..1 to 8 bit sRGB through a table"""
    global _L
    if _L is None: x=np.linspace(0,1,8193); _L=(np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)*255+.5).astype(np.uint8)
    return _L[(np.clip(a,0,1)*8192).astype(np.int32)]
def encode(a,ext='jpg',q=85,sub=True):
    """uint8 image (row 0 on top) to the bytes of a jpg or png"""
    import OpenImageIO as O
    a=np.ascontiguousarray(a); a=a[...,None] if a.ndim==2 else a; h,w,c=a.shape; fd,p=tempfile.mkstemp('.'+ext); os.close(fd); s=O.ImageSpec(w,h,c,O.UINT8)
    if ext=='jpg': s.attribute('Compression','jpeg:%d'%q); s.attribute('jpeg:subsampling','4:2:0' if sub else '4:4:4')
    else: s.attribute('png:compressionLevel',9); s.attribute('oiio:UnassociatedAlpha',1)      # keep colours as they are, also where they are transparent
    o=O.ImageOutput.create(p); assert o.open(p,s),o.geterror(); o.write_image(a); o.close(); b=open(p,'rb').read(); os.remove(p); return b

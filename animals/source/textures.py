"""Painted sheets -> texture files (system Python with Pillow): textures.py name [out]. Full size for LOD0, half for LOD1, quarter for LOD2."""
import sys,os
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
def run(name,out):
    src=f'work/{name}_tex'; dst=f'{out}/{name}/textures'; small=f'work/{name}_lod'; os.makedirs(dst,exist_ok=True); os.makedirs(small,exist_ok=True); [os.remove(f'{dst}/{f}') for f in os.listdir(dst)]; tot=0
    for f in sorted(os.listdir(src)):
        k,e=os.path.splitext(f)
        if e!='.png': continue
        im=Image.open(f'{src}/{f}'); hair=k=='Hair'; tag=k.replace('BaseColor','BC').replace('Normal','N')
        im=im.convert('RGBA' if hair else 'RGB'); n=f'T_{name}_{tag}.'+('png' if hair else 'jpg')
        for l in range(3):
            p=f'{dst}/{n}' if l==0 else f'{small}/{l}_{n}'; q=im if l==0 else im.resize((im.width>>l,im.height>>l),Image.LANCZOS)
            q.save(p,optimize=True) if hair else q.save(p,quality=(94,92,90)[l],subsampling=0 if tag.endswith('_N') else 1,optimize=True,progressive=False)
            if l==0: tot+=os.path.getsize(p)
    print(name,'textures',len(os.listdir(dst)),'files %.1f MB'%(tot/1e6))
if __name__=='__main__': run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '..')

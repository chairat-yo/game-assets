"""python make_loops.py framedir [ids] -> renders/loops/<id>.mp4 (played twice) and .webp (endless) from the frames of render_loop.py; prints how smooth each loop is, last frame to first included"""
import sys, os, glob, subprocess, numpy as np
from PIL import Image
D = sys.argv[1]; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'renders', 'loops'); os.makedirs(OUT, exist_ok=True); FPS = 15
for i in (sys.argv[2].split(',') if len(sys.argv) > 2 else sorted(os.listdir(D))):
    F = sorted(glob.glob(f'{D}/{i}/*.png')); A = [np.asarray(Image.open(f).convert('RGB').resize((480, 270 if i in ('village', 'river', 'kites', 'evening') else 384))).astype(np.int16) for f in F]
    d = np.array([np.abs(A[(k + 1) % len(A)] - A[k]).mean() for k in range(len(A))]); print(f'{i}: {len(F)} frames, change per frame {d.mean():.2f}, worst {d.max():.2f} at {d.argmax()}, last to first {d[-1]:.2f}')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-stream_loop', '1', '-framerate', str(FPS), '-i', f'{D}/{i}/{i}_%04d.png', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-crf', '20', '-preset', 'slow', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'iec61966-2-1', '-movflags', '+faststart', f'{OUT}/{i}.mp4'], check=True)
    w = 720 if i in ('village', 'river', 'kites', 'evening') else 480; P = [Image.open(f).convert('RGB') for f in F]; P = [p.resize((w, round(p.height * w / p.width)), Image.LANCZOS) for p in P]; P[0].save(f'{OUT}/{i}.webp', save_all=True, append_images=P[1:], duration=round(1000 / FPS), loop=0, quality=72, method=4)
    print('  mp4', os.path.getsize(f'{OUT}/{i}.mp4') // 1024, 'KB   webp', os.path.getsize(f'{OUT}/{i}.webp') // 1024, 'KB')

"""Keeps one headless Blender alive and runs scripts sent by run.py (avoids the slow start-up)."""
import bpy, socket, sys, io, traceback, contextlib, json, os, time
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
port = int(sys.argv[sys.argv.index('--') + 1]) if '--' in sys.argv else 9911
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1', port)); s.listen(1)
print('tg server on', port, flush=True)
while True:
    c, _ = s.accept()
    try:
        d = b''
        while not d.endswith(b'\n'):
            k = c.recv(65536)
            if not k: break
            d += k
        r = json.loads(d or b'{}')
        if r.get('quit'): c.sendall(b'bye'); c.close(); break
        for m in [m for m in sys.modules if m == 'tg' or m.startswith('tg.')]: del sys.modules[m]
        out = io.StringIO(); t = time.time()
        with contextlib.redirect_stdout(out):
            try:
                bpy.ops.wm.read_factory_settings(use_empty=True)
                sys.argv = [r['script']] + r.get('args', [])
                exec(compile(open(r['script'], encoding='utf8').read(), r['script'], 'exec'), {'__name__': '__main__', '__file__': r['script']})
            except BaseException: out.write(traceback.format_exc())
        c.sendall((out.getvalue() + f'[{time.time()-t:.1f}s]').encode('utf8', 'replace'))
    except Exception as e: print('server error', e, flush=True)
    finally: c.close()

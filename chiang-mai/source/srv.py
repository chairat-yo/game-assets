"""render server: one Blender session that stays open, so that the graphics chip is warm for every preview. Started by srv.sh; look.py hands its jobs over by itself.
A job is work/srv/j_<n>.json; the answer is work/srv/j_<n>.out (what look.py would have printed)."""
import sys, os, json, glob, time, contextlib, traceback, bpy
D = 'work/srv'; os.makedirs(D, exist_ok=True); open(f'{D}/pid', 'w').write(str(os.getpid())); n = 0; t0 = idle = time.time(); SRC = os.getcwd()
print('server', os.getpid(), flush=True)
def mem():
    import ctypes
    class C(ctypes.Structure): _fields_ = [('cb', ctypes.c_ulong), ('pf', ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in 'abcdefghi']
    c = C(); c.cb = ctypes.sizeof(C); f = ctypes.windll.psapi.GetProcessMemoryInfo; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]; g = ctypes.windll.kernel32.GetCurrentProcess; g.restype = ctypes.c_void_p; f(g(), ctypes.byref(c), c.cb); return c.g / 1e9   # private bytes
while not os.path.exists(f'{D}/stop'):
    J = sorted(glob.glob(f'{D}/j_*.json'), key=os.path.getmtime)
    if not J:
        if n and mem() > 1.5 and (time.time() - idle > 12 or os.path.exists('work/gpu/big')): print('idle, memory given back', flush=True); break     # another program needs the memory more
        time.sleep(.25); continue
    j = J[0]; o = j[:-5]
    try: q = json.load(open(j, encoding='utf8')); os.remove(j)
    except Exception: time.sleep(.2); continue
    t = time.time(); n += 1
    for k in [k for k in sys.modules if k == 'cm' or k.startswith('cm.')]: del sys.modules[k]     # the teams change their files all the time
    [os.environ.pop(k, None) for k in ('CM_TEX', 'CM_VT', 'BC_VIEW')]; os.environ.update({k: v for k, v in q['env'].items() if v}); os.environ['CM_SERVER'] = '1'
    with open(o + '.part', 'w', encoding='utf8') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            if os.path.exists('work/srv_hook.py'): exec(compile(open('work/srv_hook.py', encoding='utf8').read(), 'srv_hook.py', 'exec'), {'__name__': 'hook'})      # previews only: optional endings of model names, see there
            sys.argv = ['x', '--'] + q['arg']; exec(compile(open('look.py', encoding='utf8').read(), 'look.py', 'exec'), {'__name__': 'look', '__file__': 'look.py'})
        except BaseException: traceback.print_exc(file=f); print('FAILED', q['arg'][:2])
    for _ in range(40):                                                         # a virus scanner may still read the file
        try: os.replace(o + '.part', o + '.out'); break
        except PermissionError: time.sleep(.25)
    m = mem(); print(time.strftime('%H:%M'), n, q['arg'][:2], f'{time.time() - t:.0f}s', f'{m:.1f} GB', flush=True)
    idle = time.time()
    if n >= 40 or m > (1.5 if os.path.exists('work/gpu/big') else 3.4): break                                                  # start again with a clean memory
os.remove(f'{D}/pid')

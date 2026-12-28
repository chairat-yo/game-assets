"""python run.py script.py [args]  -> runs inside the Blender started with server.py"""
import socket, sys, json, os
port = int(os.environ.get('TG_PORT', 9911)); c = socket.create_connection(('127.0.0.1', port))
a = sys.argv[1:]
c.sendall((json.dumps({'quit': 1} if a[0] == 'quit' else {'script': os.path.abspath(a[0]), 'args': a[1:]}) + '\n').encode())
o = b''
while (k := c.recv(65536)): o += k
o = o.decode('utf8', 'replace'); sys.stdout.reconfigure(encoding='utf8')
print('\n'.join(l for l in o.splitlines() if 'Saved:' not in l and l.strip()))
sys.exit('Traceback' in o)

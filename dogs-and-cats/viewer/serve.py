"""Serves the assets folder to this computer only and opens the viewer. Usage: python serve.py [port]"""
import http.server, sys, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8144


class Handler(http.server.SimpleHTTPRequestHandler):
    # fixed types: Windows can have .js registered as plain text, which browsers refuse to run as a module
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.json': 'application/json', '.glb': 'model/gltf-binary'}

    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def log_message(self, *a):
        pass


class Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False     # on Windows a second copy would otherwise share the port silently


try:
    srv = Server(('127.0.0.1', PORT), Handler)
except OSError:
    sys.exit(f'Port {PORT} is already in use. Close the other viewer window, or run: python viewer/serve.py {PORT + 1}')
url = f'http://127.0.0.1:{PORT}/viewer/index.html'
print('Viewer:', url, '\nClose this window (or press Ctrl+C) to stop it.')
if '--no-browser' not in sys.argv:
    webbrowser.open(url)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass

"""Shows the kit in the browser:  python viewer/serve.py  then open http://127.0.0.1:8797/viewer/"""
import os, sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler as H
class S(ThreadingHTTPServer): request_queue_size = 256; daemon_threads = True      # many small files at once
class Q(H):
    extensions_map = {**H.extensions_map, '.js': 'text/javascript', '.glb': 'model/gltf-binary', '.webp': 'image/webp'}
    def end_headers(self): self.send_header('Cache-Control', 'no-cache'); super().end_headers()
    def log_message(self, *a): pass
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); port = int(sys.argv[1]) if len(sys.argv) > 1 else 8797
print(f'http://127.0.0.1:{port}/viewer/', flush=True); S(('127.0.0.1', port), Q).serve_forever()

"""Windows shortcut helper. Standard library only. Serve just the demo tree."""
import os
import json
import webbrowser
import urllib.request
import tempfile
from pathlib import Path
import threading
import subprocess
import http.server
import hashlib
import sys
import secrets
import time

HERE=Path(__file__).resolve().parent
ID=hashlib.sha256(str(HERE).encode()).hexdigest()[:14]
STATE=Path(tempfile.gettempdir())/('echofree-'+ID+'.json')
class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(HERE/'site'),**kwargs)
    def log_message(self,*args): pass
    def end_headers(self):
        self.send_header('Cache-Control','no-cache')
        super().end_headers()
    def do_POST(self):
        if self.headers.get('X-EchoFree')!=self.server.token or self.path!='/stop':
            self.send_error(403)
            return
        self.send_response(204)
        self.end_headers()
        threading.Thread(target=self.server.shutdown,daemon=True).start()
    def do_GET(self):
        if self.path=='/ping':
            self.send_response(200)
            self.send_header('X-EchoFree',ID)
            self.end_headers()
        else: super().do_GET()

def current():
    try:
        info=json.loads(STATE.read_text())
        url='http://127.0.0.1:%d/'%int(info['port'])
        with urllib.request.urlopen(url+'ping',timeout=1) as res:
            if res.headers.get('X-EchoFree')==ID: return url,info['token']
    except (OSError,ValueError,KeyError): pass
    return None,None

def serve():
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        server.token=secrets.token_hex(24)
        STATE.write_text(json.dumps(dict(port=server.server_port,token=server.token)))
        try: server.serve_forever(.15)
        finally:
            if STATE.exists() and server.token in STATE.read_text(): STATE.unlink()

def main():
    if 'serve' in sys.argv: return serve()
    url,token=current()
    if 'stop' in sys.argv:
        if url:
            req=urllib.request.Request(url+'stop',headers={'X-EchoFree':token},method='POST')
            with urllib.request.urlopen(req,timeout=3) as res: assert res.status==204
            print('Stopped EchoFree.')
        else: print('EchoFree is already stopped.')
        return
    if not url:
        kwargs=dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name=='nt' else dict(start_new_session=True)
        child=subprocess.Popen([sys.executable,str(HERE/'serve.py'),'serve'],cwd=HERE,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**kwargs)
        for _ in range(80):
            time.sleep(.1)
            url,_=current()
            if url: break
            if child.poll() is not None: break
        if not url: raise RuntimeError('Could not start the local server.')
    print(url)
    if '--no-browser' not in sys.argv: webbrowser.open(url)

if __name__=='__main__': main()

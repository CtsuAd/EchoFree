"""Check the local handoff, with no requests to the actual portfolio."""
from functools import partial
import http.server
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright
from browser import Handler

def render():
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory='.')) as server,sync_playwright() as p:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base=f'http://127.0.0.1:{server.server_port}/'
        b=p.chromium.launch(channel='chrome',headless=True)
        page=b.new_page(viewport=dict(width=1240,height=730))
        Path('work/previews').mkdir(exist_ok=True,parents=True)
        requests=[]
        page.on('request',lambda r:requests.append(r.url))
        page.goto(base+'portfolio/preview.html')
        page.wait_for_function('document.querySelector("img")?.naturalWidth>0')
        assert set(page.locator('a').evaluate_all('(as)=>as.map(a=>a.href)'))=={'https://ctsuad.github.io/EchoFree/','https://github.com/CtsuAd/EchoFree'}
        for width in (1240,375):
            page.set_viewport_size(dict(width=width,height=730))
            assert page.evaluate('document.body.scrollWidth<=innerWidth')
            page.screenshot(path=f'work/previews/card{width}.png',full_page=True)
        page.goto(base+'docs/images/architecture.svg')
        page.set_viewport_size(dict(width=1180,height=375))
        page.screenshot(path='work/previews/diagram.png')
        assert all(url.startswith(base) for url in requests)
        b.close();server.shutdown()
    print('Card hyperlinks, local requests, diagram and both preview widths passed')
if __name__=='__main__': render()

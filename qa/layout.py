"""Additional narrow width and keyboard checks on the real static page."""
import http.server
import threading
from functools import partial
from playwright.sync_api import sync_playwright
from browser import Handler

with http.server.ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory='site')) as server,sync_playwright() as p:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page()
    page.goto(f'http://127.0.0.1:{server.server_port}/')
    page.wait_for_selector('#play:enabled')
    for mode in ['listen','blind','lab']:
        page.click('[data-mode="'+mode+'"]')
        page.wait_for_selector('#play:enabled')
        for w in [320,360,375,390,414,480,600,740,741,768,820,980,981,1024,1200,1366]:
            page.set_viewport_size({'width':w,'height':812})
            overflow=page.evaluate("""() =>[...document.querySelectorAll('button,aside,.transport,#params,#regions,.editor,.bar,main')]
            .filter(el=>el.offsetWidth>0&&(el.scrollWidth>el.clientWidth+1 || el.getBoundingClientRect().right>innerWidth+1))
            .map(el=>[el.id||el.textContent.slice(0,16),el.scrollWidth,el.clientWidth])""")
            assert not overflow,(mode,w,overflow)
    page.click('[data-mode="listen"]')
    page.wait_for_selector('#play:enabled')
    page.click('#play')
    page.click('[data-key="mdf"]')
    page.keyboard.press('Space')
    assert page.locator('#play').get_attribute('aria-label')=='Play'
    print('Passed 48 mode/width combinations and Space after monitor click')
    browser.close();server.shutdown()

"""Exercise the actual static build from / and /EchoFree/. No recording devices."""
import argparse
from functools import partial
import http.server
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from playwright.sync_api import sync_playwright

class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args): pass

# Inspect only the page's own output bus. No microphone or system loopback.
PROBE="""(() => {
  const connect=AudioNode.prototype.connect;
  AudioNode.prototype.connect=function(dst,...rest){
    if(dst instanceof AudioDestinationNode && !window.testMeter){
      const a=this.context.createAnalyser();
      a.fftSize=8192;
      connect.call(this,a);
      window.testMeter=()=>{let x=new Float32Array(a.fftSize);a.getFloatTimeDomainData(x);
        return Math.max(...x.map(Math.abs))};
    }
    return connect.call(this,dst,...rest);
  };
})();"""
def exercise(browser,base,mobile,out,shots):
    errors=[];requests=[]
    page=browser.new_page(viewport={'width':390 if mobile else 1440,'height':844 if mobile else 946},
                          has_touch=mobile,is_mobile=mobile,device_scale_factor=1)
    page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('response',lambda r:errors.append(str(r.status)+r.url) if r.status>=400 else None)
    page.on('requestfailed',lambda r:errors.append(r.url+' '+str(r.failure)))
    page.on('request',lambda r:requests.append(r.url))
    page.add_init_script(PROBE)
    page.goto(base)
    pg=page.locator
    def wait():
        page.wait_for_function("!document.getElementById('play').disabled && document.getElementById('status').textContent===''")
        page.wait_for_timeout(210)
    def size():
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert page.evaluate("""[...document.querySelectorAll('button')].filter(x=>x.offsetWidth>0)
            .every(b=>b.scrollWidth<=b.clientWidth+1)""")
    def shot(name):
        if shots:
            out.mkdir(exist_ok=True,parents=True)
            page.screenshot(path=str(out/(name+('-mobile' if mobile else '')+'.png')),full_page=True)
    def t(): return float(pg('#timeline').get_attribute('aria-valuenow'))
    def click(s): pg(s).click()
    wait();size()
    assert t()==0 and pg('#play').get_attribute('aria-label')=='Play'
    shot('studio')
    click('#mute')
    assert pg('#volume').input_value()=='0'
    click('#mute')
    assert pg('#volume').input_value()=='38'
    pg('#volume').fill('32')
    assert pg('#volText').text_content()=='32%'
    click('#play')
    page.wait_for_function("Number(document.querySelector('#timeline').getAttribute('aria-valuenow'))>.7")
    peak=max(page.evaluate('testMeter()') for _ in range(4))
    assert peak>1.e-4,peak
    start=t()
    for k in ['nlms','mdf','hybrid','near','far','mic']:
        click(f'button[data-key="{k}"]')
        page.wait_for_timeout(90)
        assert t()>=start and t()-start<2
        start=t()
    click('#play')
    stop=t();page.wait_for_timeout(150);assert t()==stop
    rect=pg('#timeline').bounding_box()
    def point(frac):
        return (rect['x']+rect['width']*frac,rect['y']+rect['height']*.47)
    page.mouse.click(*point(.53))
    assert abs(t()-9.964)<.15,t()
    page.mouse.move(*point(.18));page.mouse.down()
    page.mouse.move(*point(.36),steps=5);page.mouse.up()
    assert pg('#range').is_visible() and abs(t()-3.384)<.18
    click('#loop')
    # A short selected loop must wrap and keep the same clock across tracks.
    page.mouse.move(*point(.48));page.mouse.down()
    page.mouse.move(*point(.525),steps=4);page.mouse.up()
    click('#play');page.wait_for_timeout(1170)
    assert 8.94<t()<9.86
    click('#play');click('#loop')
    click('#regions button:nth-child(3)')
    page.wait_for_timeout(300)
    assert 7.2<=t()<8.5 and pg('#play').get_attribute('aria-label')=='Pause'
    click('#tracks button[data-key="hybrid"]')
    page.wait_for_timeout(300);shot('hybrid')
    page.keyboard.press('Space')
    assert pg('#play').get_attribute('aria-label')=='Play'
    page.keyboard.press('1')
    assert pg('[data-key="mic"]').get_attribute('aria-pressed')=='true'
    page.keyboard.press('l')
    assert not pg('#range').is_visible()
    page.keyboard.press('ArrowRight')
    assert t()>8
    for i in [1,2,3,0]:
        click(f'#scenes button[data-i="{i}"]');wait();size()
        assert pg('#tracks button').count()==6
    if mobile:
        pg('#play').tap()
        page.wait_for_timeout(450)
        pg('[data-key="mdf"]').tap()
        assert t()>.25
        pg('#play').tap()
    click('#help');assert pg('#guide').is_visible();page.keyboard.press('Escape')
    click('[data-mode="blind"]');wait();size()
    assert pg('#tracks button').count()==2 and pg('#voteA').is_disabled()
    click('#play');page.wait_for_timeout(680)
    click('[data-key="B"]');page.wait_for_timeout(680)
    shot('blind')
    click('#voteB')
    assert 'You chose' in pg('#question').text_content()
    assert page.evaluate("!!localStorage.getItem('echofree.lastChoice')")
    click('#shuffle');wait()
    assert pg('#voteA').is_disabled()
    click('#scenes button[data-i="3"]');wait()
    assert 'Hybrid' not in pg('#cue').text_content()
    assert 'reference' not in pg('#cue').text_content()
    click('[data-mode="lab"]');wait();size()
    for selector,value in [('#delay','89'),('#step','0.36'),('#strength','55')]:
        pg(selector).fill(value)
    click('#process');wait()
    assert '89' in pg('#delayValue').text_content()
    click('[data-key="nlms"]');click('#play')
    page.wait_for_timeout(1100);worker_peak=page.evaluate('testMeter()')
    assert worker_peak>1e-5,worker_peak
    click('#play');shot('lab')
    click('[data-mode="listen"]');wait()
    assert all(url.startswith(base) for url in requests),requests
    assert not errors,errors
    page.close()
    return dict(mobile=mobile,prefix='EchoFree' if 'EchoFree/' in base else '/',requests=len(requests),
                console_errors=errors,peak=peak,worker_peak=worker_peak)

def run(site,out):
    results=[]
    with sync_playwright() as p,tempfile.TemporaryDirectory() as tmp:
        browser=p.chromium.launch(channel='chrome',headless=True)
        shutil.copytree(site,Path(tmp)/'EchoFree')
        for prefix,folder in [('',site),('EchoFree/',tmp)]:
            with http.server.ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=folder)) as server:
                threading.Thread(target=server.serve_forever,daemon=True).start()
                url=f'http://127.0.0.1:{server.server_port}/'+prefix
                for mobile in [False,True]:
                    r=exercise(browser,url,mobile,out,not prefix)
                    r['browser']=browser.version
                    print(r,flush=True);results.append(r)
                server.shutdown()
        browser.close()
    (out/'browser.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--site',type=Path,default=Path('site'))
    p.add_argument('--out',type=Path,default=Path('docs/images'))
    a=p.parse_args()
    run(a.site,a.out)

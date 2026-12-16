from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path.cwd()/'outputs/h3/experiments/cast-20261215'
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu'])
    p=b.new_page(offline=True,viewport=dict(width=1440,height=1000))
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)[:140]))
    p.goto((out/'review.html').as_uri(),timeout=60000)
    p.wait_for_function("v.every(x=>x.readyState>=2 && x.videoWidth===840 && Math.abs(x.duration-15)<.06)")
    assert p.locator('figure img').count()==3 and p.evaluate('[...document.images].every(x=>x.naturalWidth===1344)')
    p.click('#a')
    assert p.evaluate('v.map(x=>x.muted)')==[False,True]
    p.click('#first')
    p.wait_for_function("v.every(x=>x.currentTime>5.65&&!x.paused)")
    p.wait_for_function("v.every(x=>x.currentTime<4.8&&!x.paused)")
    p.click('#play')
    p.click('#next')
    p.wait_for_function("v.every(x=>x.paused&&!x.seeking)")
    f=p.evaluate('frame()')
    p.click('#prev')
    p.wait_for_function('v.every(x=>!x.seeking)')
    assert p.evaluate('frame()')==f-1
    p.click('#b')
    assert p.evaluate('v.map(x=>x.muted)')==[True,False]
    p.click('#second')
    p.click('#speed')
    p.wait_for_function("v.every(x=>x.currentTime>=10.03&&x.playbackRate===0.5)")
    p.click('#play')
    p.evaluate('jump(242)')
    p.wait_for_function("v.every(x=>!x.seeking && x.paused)")
    assert p.evaluate('Math.abs(v[0].currentTime-v[1].currentTime)<.01')
    p.screenshot(path=str(out/'compare.png'),full_page=True)
    p.locator('figure button').nth(2).click()
    p.wait_for_function("v.every(x=>x.currentTime>10.3&&!x.paused) && !loop")
    p.set_viewport_size(dict(width=390,height=844))
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    print('OK offline playback, audio switch, cuts, frame step, still navigation, mobile width')
    b.close()

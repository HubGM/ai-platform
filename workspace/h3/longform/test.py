import sys
from playwright.sync_api import sync_playwright
from pathlib import Path
out=Path.cwd()/'outputs/h3/experiments'/('dual-20261215' if '--dual' in sys.argv else 'longform-20261214')
fixed='--fixed' in sys.argv
name='fixed' if fixed else 'review'
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--autoplay-policy=no-user-gesture-required'])
    p=browser.new_page(offline=True,viewport={'width':1410,'height':960})
    errors=[]
    p.on('pageerror',lambda error: errors.append(str(error)[:100]))
    p.goto((out/(name+'.html')).as_uri(),timeout=90000)
    for key,n in [('short',6),('long',12)]:
        p.click('#'+key)
        p.wait_for_function('v.readyState>=2 && Math.abs(v.duration-current.seconds)<.08 && v.videoWidth===1344')
        assert p.locator('#actions button').count()==(n//2 if fixed else n)
        p.locator('#actions button').nth(1).click()
        p.wait_for_function('!v.paused && v.currentTime>6.7' if not fixed else '!v.paused && v.currentTime>10.15')
        p.evaluate('v.pause()')
        p.click('#prev')
        p.wait_for_function('!v.seeking')
        t=p.evaluate('v.currentTime')
        p.click('#next')
        p.wait_for_function('!v.seeking')
        assert abs((p.evaluate('v.currentTime')-t)*24-1)<.1
        p.click('#rate')
        assert p.evaluate('v.playbackRate')==.5
        p.click('#replay')
        p.wait_for_function('!v.paused && v.currentTime<6.4' if not fixed else '!v.paused && v.currentTime<9.9')
        p.evaluate('v.pause()')
        p.screenshot(path=str(out/(name+'-'+key+'.png')))
        print(key,p.evaluate('[v.duration,actions.children.length,v.videoWidth,v.videoHeight]'))
    assert not errors,errors
    browser.close()

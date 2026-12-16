from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path.cwd()/'outputs/h3/experiments/steady-20261215'
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu','--autoplay-policy=no-user-gesture-required'])
    p=b.new_page(offline=True,viewport=dict(width=1350,height=940))
    errors=[]
    p.on('pageerror',lambda err:errors.append(str(err)[:150]))
    p.goto((out/'review.html').as_uri(),timeout=90000)
    for key,seconds in [('s',30),('l',60),('ab',30)]:
        p.click('#'+key)
        p.wait_for_function('sec=>v.every(x=>x.readyState>=2&&x.videoWidth===840&&Math.abs(x.duration-sec)<.08)',arg=seconds)
        assert p.locator('#notes button').count()==seconds//(5 if key=='ab' else 10)
        p.click('#listenA')
        assert p.evaluate('v.map(x=>x.muted)')==[False,True]
        p.locator('#notes button').nth(1).click()
        p.wait_for_function('v.every(x=>x.currentTime>4.95&&!x.paused)')
        p.click('#play')
        p.wait_for_function('v.every(x=>x.paused&&!x.seeking)')
        p.click('#listenB')
        assert p.evaluate('v.map(x=>x.muted)')==[True,False]
        p.click('#back')
        p.wait_for_function('v.every(x=>!x.seeking)')
        t=p.evaluate('v[0].currentTime')
        p.click('#next')
        p.wait_for_function('v.every(x=>!x.seeking)')
        assert all(abs((z-t)*24-1)<.1 for z in p.evaluate('v.map(x=>x.currentTime)'))
        p.click('#rate')
        assert p.evaluate('v.every(x=>x.playbackRate===0.5)')
        p.click('#bad')
        p.wait_for_function('v.every(x=>!x.seeking)')
        assert p.evaluate('Math.abs(v[0].currentTime-v[1].currentTime)<.05')
        p.screenshot(path=str(out/f"compare-{key if key=='ab' else seconds}.png"))
        assert p.locator('.wave.selected i').count()==8*seconds
        p.click('#peak')
        p.wait_for_function('v.every(x=>!x.paused&&!x.seeking)')
        assert p.evaluate('Math.abs(v[1].currentTime-Math.max(0,group.clips[1].levels.indexOf(Math.max(...group.clips[1].levels))/8-1))<0.6')
        p.click('#play')
        print(seconds,p.evaluate('v.map(x=>[x.duration,x.currentTime])'))
    p.set_viewport_size(dict(width=390,height=844))
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    b.close()

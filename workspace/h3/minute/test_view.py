from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path.cwd()/'outputs/h3/experiments/minute-20261215'
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu'])
    p=b.new_page(offline=True,viewport=dict(width=1440,height=960))
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)[:180]))
    p.goto((out/'review.html').as_uri(),timeout=60000)
    p.wait_for_function('v.readyState>=2&&v.videoWidth===1008&&Math.abs(v.duration-60)<.08')
    assert p.locator('article button').count()==12
    assert p.evaluate('[...document.images].every(x=>x.naturalWidth===672)')
    for i in [0,3,6,9,11]:
        p.locator('article button').nth(i).click()
        p.wait_for_function('i=>!v.paused&&!v.seeking&&idx===i&&v.currentTime>i*5+.1',arg=i)
        p.click('#play')
        assert p.evaluate('v.paused')
    p.click('#next');p.wait_for_function('!v.seeking')
    n=p.evaluate('frame()')
    p.click('#back');p.wait_for_function('!v.seeking')
    assert p.evaluate('frame()')==n-1
    p.click('#mute')
    assert p.evaluate('v.muted')
    p.click('#mute')
    p.click('#repeat')
    p.evaluate('jump(7*120-10)')
    p.wait_for_function('idx===6&&!v.seeking')
    p.click('#play')
    p.wait_for_function('v.currentTime<31&&v.currentTime>=30&&idx===6&&!v.seeking')
    p.click('#speed')
    assert p.evaluate('v.playbackRate===.5')
    p.click('#play')
    p.screenshot(path=str(out/'screen.png'),full_page=True)
    p.set_viewport_size(dict(width=390,height=844))
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    print('OK offline player, 12 keyframes, scene links, frame stepping, mute, loop, slow playback, mobile width')
    b.close()

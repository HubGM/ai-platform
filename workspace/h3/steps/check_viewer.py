from pathlib import Path
from playwright.sync_api import sync_playwright
import json
root=Path.cwd()
folder=root/'outputs/h3/experiments'/(root/'logs/h3/steps/latest').read_text().strip()
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking','--autoplay-policy=no-user-gesture-required'])
    page=browser.new_page(viewport={'width':1460,'height':910},offline=True)
    errors=[]
    page.on('pageerror',lambda exc:errors.append(str(exc)[:180]))
    page.goto((folder/'compare.html').as_uri(),timeout=60000)
    for shot in [2,1]:
        if shot==1:page.click('[data-shot="1"]')
        page.wait_for_function('videos.length===3 && videos.every(v=>v.readyState>=2 && v.videoWidth===1344)')
        page.click('#a30')
        assert page.evaluate('videos.map(v=>v.muted)')==[True,False,True]
        page.click('#play')
        page.wait_for_function('videos.every(v=>v.currentTime>1.1&&!v.paused)',timeout=15000)
        page.click('#play')
        page.evaluate('seek(60)')
        page.wait_for_function('videos.every(v=>!v.seeking && Math.abs(v.currentTime-2.5)<.02)')
        page.click('#next')
        page.wait_for_function('videos.every(v=>!v.seeking && Math.abs(v.currentTime-61/24)<.02)')
        page.screenshot(path=str(folder/f'check-{shot}.png'))
        page.click('#play')
        page.wait_for_function('!playing',timeout=12000)
        assert page.evaluate('videos.every(v=>v.currentTime>5 && !v.error)')
        print('Playback, seek, step and audio selection OK',shot)
    print(errors)
    assert not errors
    browser.close()

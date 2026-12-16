from pathlib import Path
from playwright.sync_api import sync_playwright
import json,sys
root=Path.cwd()
out=root/'outputs/h3/comfyui/comparisons'/sys.argv[1]
data=json.loads((out/'selection.json').read_text())
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking','--autoplay-policy=no-user-gesture-required'])
    page=browser.new_page(offline=True,viewport={'width':1480,'height':860})
    page.set_default_timeout(9000)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((out/'index.html').as_uri())
    assert page.locator('article').count()==len(data['rows'])
    page.wait_for_function('[...document.querySelectorAll("video")].every(v=>v.readyState>=2 && v.duration>4.9)')
    page.click('#replay')
    page.wait_for_function('[...document.querySelectorAll("video")].every(v=>v.currentTime>.25)')
    page.locator('article button').last.click()
    assert page.evaluate('[...document.querySelectorAll("video")].filter(v=>!v.muted).length')==1
    page.click('#stop')
    page.evaluate('slider.value=2.5;slider.dispatchEvent(new Event("input"))')
    page.wait_for_function('[...document.querySelectorAll("video")].every(v=>v.paused&&!v.seeking&&Math.abs(v.currentTime-2.5)<.2)')
    page.screenshot(path=str(root/'logs/h3/repair/comparison.png'))
    page.set_viewport_size(dict(width=390,height=800))
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors,errors
    print('PASS',len(data['rows']),'versions, offline playback, seeking, switch audio, mobile')
    browser.close()

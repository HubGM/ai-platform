from pathlib import Path
import json,sys
from playwright.sync_api import sync_playwright

root = Path.cwd()
folder = root/'outputs/h3/comfyui/vision'/sys.argv[1]
data = json.loads((folder/'review.json').read_text())
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'])
    page=browser.new_page(offline=True,viewport={'width':1350,'height':900})
    page.set_default_timeout(5000)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((folder/'review.html').as_uri())
    cards=page.locator('article')
    assert cards.count()==len(data['rows'])
    assert page.evaluate('[...document.images].slice(0,-1).every(i=>i.complete && i.naturalWidth>0)')
    page.screenshot(path=str(root/'logs/h3/vision'/(folder.name+'.png')))
    page.locator('button').first.click()
    assert page.locator('dialog').is_visible()
    page.keyboard.press('Escape')
    page.check('input')
    assert page.locator('article:visible').count()==page.locator('article[data-check="1"]').count()
    page.uncheck('input')
    for i in range(cards.count()):
        with page.expect_download() as download:
            cards.nth(i).locator('a').click()
        obj=json.loads(download.value.path().read_text())
        graph=json.loads((root/'workspace/comfy/37-api.json').read_text())['extra_data']['extra_pnginfo']['workflow']
        graph['nodes'][0]['widgets_values']=[folder.name,i+1,'',1]
        assert obj==graph
    page.set_viewport_size(dict(width=390,height=800))
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors, errors
    print('Verified',folder.name,cards.count(),'downloads, offline preview, filter, mobile')
    browser.close()

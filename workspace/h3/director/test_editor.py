from pathlib import Path
import json
from playwright.sync_api import sync_playwright
base=Path.cwd()/'outputs/h3/comfyui/storyboards/minute-a177f6355ba1'
out=Path.cwd()/'outputs/h3/experiments/director-20261215'
def read(f):return json.loads(f.read_text())
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'])
    p=browser.new_page(offline=True,viewport={'width':1390,'height':940})
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)[:180]))
    p.goto((base/'editor.html').as_uri())
    assert p.locator('article').count()==6,errors
    assert p.evaluate('Array.from(document.images).every(i=>i.naturalWidth===672)')
    p.screenshot(path=str(out/'editor.png'),full_page=True)
    def export():
        with p.expect_download(timeout=5000) as dl:p.click('#save')
        return read(dl.value.path())
    assert export()==read(base/'film-workflow.json')
    p.select_option('#which','2')
    orig=read(base/'film-scene-2.json')
    assert export()==orig
    text=p.locator('article').nth(3).locator('textarea').first
    text.fill('坏|输入')
    p.click('#save')
    assert p.locator('#notice').get_attribute('class')=='err'
    text.fill('镜头缓缓向右移动，海面响起低沉汽笛声。')
    new=export()
    def node(g,idx):return next(n for n in g['nodes'] if n['id']==idx)
    assert node(new,2)==node(orig,2)
    assert node(new,3)['widgets_values'][2].startswith(text.input_value()+' | ')
    p.locator('article').nth(3).locator('footer button').click()
    assert export()==orig
    p.set_viewport_size({'width':390,'height':844})
    p.evaluate('window.scrollTo(0,0)')
    assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
    p.screenshot(path=str(out/'mobile.png'))
    assert not errors,errors
    print('OK offline / 6 stills / exported 2 scenes or scene 2 / edit / reject pipe / restore / mobile')
    browser.close()

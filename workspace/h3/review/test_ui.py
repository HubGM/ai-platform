import json,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path.cwd()
out=root/'outputs/h3/experiments/review-20261215'
log=root/'logs/h3/review'
def report(k):
    if k in ('34','35'):
        s=json.loads((root/f'logs/comfy/accept-h3/{k}.history.json').read_text())['outputs']['7']['text'][0]
    else:s=(log/f'{k}.out').read_text()
    return Path(s.splitlines()[-1])
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking','--autoplay-policy=no-user-gesture-required'])
    page=browser.new_page(offline=True,viewport={'width':1350,'height':920})
    page.set_default_timeout(6500)
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)[:170]))
    for k in ['34','near','35','quiet']:
        page.goto(report(k).as_uri())
        if k in ['34','near']:
            assert page.locator('article').count()==(3 if k=='34' else 2),errors
            assert page.evaluate('Array.from(document.querySelectorAll(".strip img")).every(img=>img.naturalWidth===672)')
            page.locator('.strip button').first.click()
            assert page.locator('dialog').is_visible()
            page.click('#close')
            if k=='34':
                for i in range(3):
                    with page.expect_download() as dl:page.locator('.export').nth(i).click()
                    got=json.loads(dl.value.path().read_text())
                    expected=json.loads(subprocess.check_output([root/'bin/h3-story','--export','minute-5de7b0e33994','--scene',str(i+1),'--stdout']))
                    assert got==expected
                    if i==2:assert got==json.loads((root/'outputs/h3/comfyui/storyboards/minute-5de7b0e33994/film-scene-3.json').read_text())
            else:assert not page.locator('article h2').filter(has_text='排名').count() and '构图差异排名' not in page.locator('body').inner_text()
        else:
            page.wait_for_function('document.querySelector("video").readyState>=2')
            assert page.locator('.shot').count()==6
            if k=='quiet':
                page.select_option('#filter','flag')
                assert page.locator('.shot').count()==2
                target=22.25
            else:
                target=15
            page.locator('.shot').nth(0 if k=='quiet' else 3).click()
            page.wait_for_function('t=>{let v=document.querySelector("video");return !v.paused&&!v.seeking&&v.currentTime>=t&&v.currentTime<t+2}',arg=target)
            page.evaluate('document.querySelector("video").pause()')
        page.screenshot(path=str(out/(k+'.png')),full_page=True)
        with page.expect_download() as dl:page.click('#csv')
        assert dl.value.path().stat().st_size>45
        page.set_viewport_size(dict(width=390,height=840))
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),k
        page.set_viewport_size(dict(width=1350,height=920))
        print(k,'OK')
    assert not errors,errors
    browser.close()

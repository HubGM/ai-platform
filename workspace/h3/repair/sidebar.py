from playwright.sync_api import sync_playwright
from pathlib import Path
import re,json,sys
idx=sys.argv[1]
assert idx in ['38','39','40']
p=Path.cwd()
base='http://127.0.0.1:8188'
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'])
    ctx=b.new_context(http_credentials=dict(username='chyan',password=(p/'workspace/comfy/private/password').read_text().strip(),origin=base),locale="zh-CN",viewport={'width':1465,'height':860})
    page=ctx.new_page()
    def route(r):
        q=r.request
        if q.url.startswith((base+'/','data:','blob:')) and q.method in ('GET','HEAD','OPTIONS'):r.continue_()
        elif q.url.startswith(base+'/'):r.fulfill(status=200,content_type='application/json',body='{}')
        else:r.abort()
    page.route('**/*',route)
    page.goto(base+'/')
    page.wait_for_function('window.app?.canvas && window.app?.graph && !!window.LiteGraph?.registered_node_types?.H3SaveClip',timeout=35000)
    page.wait_for_timeout(1600)
    print('sidebar',page.evaluate('''[...document.querySelectorAll("button,[role=button]")].filter(b=>{let r=b.getBoundingClientRect();return r.left<56&&r.height&&r.top<500}).map(b=>[b.innerText,b.title,b.getAttribute('aria-label'),b.getBoundingClientRect().top])'''))
    try:
        page.keyboard.press("w")
        page.wait_for_timeout(1200)
        print(page.locator('body').inner_text()[:750])
        page.screenshot(path='tmp/comfy/'+idx+'-open.png',clip={'x':0,'y':0,'width':485,'height':850})
        link=page.get_by_text(re.compile('^'+idx+' H3 ')).first
        link.click(timeout=3500)
        page.wait_for_timeout(1200)
        print('after click',page.evaluate('app.graph._nodes.map(n=>n.type)'))
        if not page.evaluate('app.graph._nodes.some(n=>["H3SmartRepair","H3QuietAudio","H3CompareTakes"].includes(n.type))'):
            link.dblclick(timeout=2500)
            page.wait_for_timeout(1200)
        actual=page.evaluate('async ()=>(await app.graphToPrompt()).output')
        ref=json.loads((p/'workspace/comfy'/(idx+'-api.json')).read_text())['prompt']
        assert actual.keys()==ref.keys() and all(actual[k]['inputs']==ref[k]['inputs'] for k in ref)
        print(idx,'validated',page.locator('body').inner_text()[:140])
    finally:
        page.screenshot(path='tmp/comfy/'+idx+'-result.png')
        b.close()

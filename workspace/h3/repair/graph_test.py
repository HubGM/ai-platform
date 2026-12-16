from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
p=Path.cwd()
logs=p/'logs/comfy'
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=["--disable-gpu","--disable-background-networking"])
    ctx=browser.new_context(http_credentials=dict(username="chyan",password=(p/'workspace/comfy/private/password').read_text().strip(),origin="http://127.0.0.1:8188"),viewport={"width":1550,"height":940})
    page=ctx.new_page()
    page.on("response",lambda r: print("HTTP error",r.status,r.url.split("?")[0][:180]) if r.status>=400 else None)
    page.on("pageerror",lambda e: print("page error",str(e)[:260],flush=True))
    page.on("console",lambda m: print(m.type,m.text[:220],flush=True) if m.type=="error" else None)
    page.on("websocket",lambda ws:print('socket',ws.url.split("?")[0],flush=True))
    page.route("**/*",lambda r:r.continue_() if r.request.url.startswith(('http://127.0.0.1:8188/','data:','blob:')) else r.abort())
    try:
        resp=page.goto('http://127.0.0.1:8188/',timeout=60000)
        print('status',resp.status)
        page.wait_for_function('window.app && window.app.graph && window.app.canvas && !!window.LiteGraph?.registered_node_types?.H3SaveClip',timeout=35000)
        page.wait_for_timeout(2500)
        print('page text',page.locator('body').inner_text()[:300])
        print('initial',page.evaluate('app.graph._nodes.map(n=>n.type)'))
        page.screenshot(path=str(logs/"repair-first.png"))
        for file in [next((p/'tmp/longform/workflows').glob(num+' H3 *.json')) for num in ('38','39','40')]:
            data=json.loads(file.read_text())
            print('test',file.name)
            page.evaluate('async data => {await app.loadGraphData(data, true, true)}',data)
            page.wait_for_timeout(1000)
            result=page.evaluate('async () => (await app.graphToPrompt()).output')
            (logs/(file.name[:2]+'-browser.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print(str(result.get('3'))[:670],flush=True)
            reference=json.loads((p/'workspace/comfy'/(file.name[:2]+'-api.json')).read_text())['prompt']
            for k,node in reference.items():
                assert result[k]['class_type']==node['class_type']
                for name,value in node['inputs'].items():
                    assert result[k]['inputs'].get(name)==value,(k,name,str(result[k]['inputs'].get(name))[:80])
            page.screenshot(path=str(logs/(file.name[:2]+'-browser.png')))
        print('done')
    finally:
        page.screenshot(path=str(logs/'repair-ui.png'))
        browser.close()

from boards import *
from playwright.sync_api import sync_playwright
base='http://127.0.0.1:8188'
folder,plan,meta,_=board('32c')
comfy=root/'workspace/comfy'
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,args=['--disable-gpu','--disable-background-networking'])
    ctx=browser.new_context(http_credentials=dict(username='chyan',password=(comfy/'private/password').read_text().strip(),origin=base))
    page=ctx.new_page()
    def local(r):
        url=r.request.url
        if url.startswith((base+'/','data:','blob:','file:')) and r.request.method in ('GET','HEAD','OPTIONS'):r.continue_()
        elif url.startswith(base+'/'):r.fulfill(status=200,content_type='application/json',body='{}')
        else:r.abort()
    page.route('**/*',local)
    page.goto((folder/'editor.html').as_uri())
    page.select_option('#which','2')
    with page.expect_download() as download:page.click('#save')
    graph=read(download.value.path())
    assert graph==read(folder/'film-scene-2.json')
    page.goto(base+'/')
    page.wait_for_function('window.app?.canvas && window.app?.graph && !!window.LiteGraph?.registered_node_types?.H3SaveClip')
    page.wait_for_timeout(1800)
    page.evaluate('async data=>await app.loadGraphData(data,true,true)',graph)
    page.wait_for_timeout(1100)
    prompt=page.evaluate('async ()=>(await app.graphToPrompt()).output')
    browser.close()
assert set(prompt)=={'2','3','4','5','6'}
b=prompt['2']['inputs']
v=prompt['3']['inputs']
assert b['seed']==plan['seed']+3 and b['reuse'] and b['description']==plan['description']
assert b['scenes']==plan['scenes'].splitlines()[1] and b['name']==meta['name']
assert v['script']==plan['script'].splitlines()[1] and v['subject']==plan['subject']
assert v['length']=='全部场次' and v['mode']=='独立首帧' and v['reuse'] and v['seed']==24153
for k,h in [('5','sha256'),('6','profile_sha256')]:
    assert sha(comfy/'input'/prompt[k]['inputs']['image'])==meta[h]
write(comfy/'33scene-api.json',dict(prompt=prompt,extra_data=dict(extra_pnginfo=dict(workflow=graph))))
print('Verified editor download, import and parameters for scene 2')

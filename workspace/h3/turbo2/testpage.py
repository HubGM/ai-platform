from playwright.sync_api import sync_playwright
from pathlib import Path
folder=Path.cwd()/'outputs/h3/experiments/turbo2-20261214'
with sync_playwright() as pw:
    b=pw.chromium.launch(headless=True,args=['--disable-gpu','--autoplay-policy=no-user-gesture-required'])
    page=b.new_page(offline=True,viewport={'width':1400,'height':940})
    errs=[]
    page.on('pageerror',lambda e:errs.append(str(e)[:110]))
    page.goto((folder/'compare.html').as_uri())
    page.wait_for_function('v.length===2&&v.every(x=>x.readyState>=2&&x.videoWidth===1344)')
    page.evaluate('''async()=>{window.ctx=new AudioContext();await ctx.resume();
      window.meters=v.map(x=>{let src=ctx.createMediaElementSource(x),a=ctx.createAnalyser();src.connect(a);a.connect(ctx.destination);return a});
      window.peaks=[0,0];setInterval(()=>meters.forEach((a,i)=>{let d=new Float32Array(a.fftSize);a.getFloatTimeDomainData(d);peaks[i]=Math.max(peaks[i],...d)}),15)}''')
    for index in [1,0]:
        page.locator('.audio').nth(index).click()
        assert page.evaluate('v.map(x=>x.muted)')==([True,False] if index else [False,True])
        page.click('#play')
        page.wait_for_function('v.every(x=>!x.paused&&x.currentTime>.4)')
        page.wait_for_function('!active',timeout=26000)
        print(page.evaluate('v.map(x=>[x.currentTime,x.getVideoPlaybackQuality().totalVideoFrames])'))
    page.evaluate('seek(59)')
    page.click('#next')
    page.wait_for_function('v.every(x=>!x.seeking&&Math.abs(x.currentTime-2.5)<.02)')
    print(page.evaluate('peaks'))
    assert all(x>.001 for x in page.evaluate('peaks')) and not errs
    page.screenshot(path=str(folder/'viewer.png'))
    for i in (1,2,3,4,0):
        page.locator("#tabs button").nth(i).click()
        page.wait_for_function("v.every(x=>x.readyState>=2 && x.videoWidth===1344 && Math.abs(x.duration-last/24)<.2)")
        page.evaluate("seek(last)")
        page.wait_for_function("v.every(x=>!x.seeking && Math.abs(x.currentTime-last/24)<.02)")
        print(page.locator("h2").all_text_contents(),page.locator("output").inner_text())
    assert not errs
    b.close()

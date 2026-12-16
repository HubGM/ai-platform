"""Portable offline viewer for the 09 paper boat sample."""
from pathlib import Path
import base64,html,json,subprocess
root=Path(__file__).resolve().parents[2]
def data(b):return base64.b64encode(b).decode('ascii')
def read(f):return json.loads(f.read_text())
def main():
    result=read(root/'logs/comfy/accept-h3/09.acceptance.json')
    folder=Path(result['folder'])
    info=read(folder/'timeline.json')
    board=root/'outputs/h3/comfyui'/info['board']
    names=['风起','一滴水','远去']
    cards=[]
    for i,(name,shot,m) in enumerate(zip(names,info['shots'],result['shots'])):
        jpg=subprocess.check_output([root/'bin/ffmpeg','-v','error','-i',board/f'frame-{i+1:02}.png','-vf','scale=672:384','-q:v','2','-f','image2pipe','-c:v','mjpeg','-'])
        text=html.escape(shot['spec']['args']['prompt'])
        cards.append(f'''<article><button data-i="{i}" aria-label="跳到第{i+1}镜"><img alt="{name}分镜" src="data:image/jpeg;base64,{data(jpg)}"><span><b>0{i+1}　{name}</b><time>00:{i*5:02} ↗</time></span></button>
        <details><summary>提示词与实测数据</summary><p>{text}</p><small>种子 {shot['spec']['sampling']['seed']}　·　{shot['seconds']:.1f} 秒<br>首帧 SSIM {m['input_ssim']:.3f}　·　{m['lufs']} LUFS</small></details></article>''')
    mp4=data((folder/'h3-vscode.mp4').read_bytes())
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>纸船 · 三镜短片</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0c191b;color:#f5f3e8;font:16px/1.6 system-ui,"Microsoft Yahei",sans-serif}main{max-width:1030px;margin:auto;padding:28px 4vw 48px}header,button span,footer{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
    h1{font:500 34px/1.2 serif;letter-spacing:.15em;margin:8px 0 18px}small,time,footer,summary{color:#b8c9c5;font-size:13px}header small{letter-spacing:.1em}a,time{color:#f9ce59;text-decoration:none}
    video,img{display:block;width:100%;aspect-ratio:7/4;object-fit:cover}video{background:#000;border-radius:9px;max-height:58vh;object-fit:contain}
    section{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}article{min-width:0}button{background:#172b2c;color:inherit;font:inherit;display:block;padding:0;border:2px solid transparent;border-radius:8px;overflow:hidden;width:100%;cursor:pointer}
    button span{padding:10px 12px}button[aria-current=true],button:hover{border-color:#f9ce59}details{padding:10px 4px}summary{cursor:pointer}p{font-size:14px;color:#d4ded8}footer{border-top:1px solid #365250;margin-top:18px;padding-top:14px}
    @media(max-width:640px){section{grid-template-columns:1fr}button{display:flex;align-items:center}button img{width:38%}button span{flex:1}video{position:sticky;top:0;z-index:1}}
    </style><main><header><div><small>09　/　MINIMAX H3　＋　KLEIN</small><h1>纸船</h1></div><a download="paper-boat.mp4" id="save">保存有声短片 ↓</a></header>
    <video controls playsinline preload="metadata" src="data:video/mp4;base64,VIDEO_DATA"></video>
    <p>点击分镜，从对应镜头播放。展开下方记录可查看每一镜的动作和声音提示。</p><section>CARDS</section>
    <footer><span>1344 × 768　 /　24 fps　 /　15 秒</span><span>首镜计时包含四卡模型启动</span></footer></main>
    <script>const film=document.querySelector('video'),cards=[...document.querySelectorAll('button')];document.querySelector('#save').href=film.src;
    function mark(){cards.forEach((b,i)=>b.setAttribute('aria-current',String(i===Math.min(2,Math.floor(film.currentTime/5)))))}
    cards.forEach((b,i)=>b.onclick=()=>{film.currentTime=i*5;film.play();mark()});film.ontimeupdate=mark;mark()</script></html>"""
    (folder/'paper-boat.html').write_text(page.replace('CARDS',''.join(cards)).replace('VIDEO_DATA',mp4))
if __name__=='__main__':main()

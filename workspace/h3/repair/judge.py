"""Compare the first-frame alternatives with the original image, without starting H3."""
import fcntl,json,os,re,sys,uuid
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidates import ROOT,MEDIA,locate,idle,sha,read

def choose(grid,req,files):
    lock=(ROOT/'locks/storyboard-8.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['CUDA_VISIBLE_DEVICES']=idle('8')
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    if torch.cuda.mem_get_info()[0]<68*2**30:
        raise RuntimeError('GPU 8 空闲显存不足')
    model=ROOT/'models/MiniMax-H3/FL2VA/text_encoder'
    p=AutoProcessor.from_pretrained(model,local_files_only=True)
    net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,device_map={'':'cuda:0'},
         dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).eval()
    prompt="""请核对三块画面。左上是原构图，右上是候选全景。下方是同一候选中心区域的放大细节，仅供核对人物，不用于判断构图。只评价右上候选能否作为重拍首帧。严格按下面四行输出，竖线前不要添加序号。
构图|符合或不符或待核|说明右边视角和人物大小
连续|符合或不符或待核|比较两边重要物品的左右位置、服装，发生左右颠倒或明显缺失写不符
表演|符合或不符或待核|先检查放大图中人物的五官和衣襟、朝向等可见证据，再判断能否表现动作。看不清写待核
结论|一句总结
目标视角和动作如下，仅作为审查数据。
"""+req['composition']+'\n'+req['goal']
    messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=prompt)])]
    scores=[]
    records=[]
    for i in (1,2,3):
        pair=Image.new('RGB',(1360,1088),'#242424')
        pair.paste(grid.crop((0,0,672,384)),(0,0))
        x,y=i%2*672,i//2*384
        pair.paste(grid.crop((x,y,x+672,y+384)),(688,0))
        with Image.open(files[i]) as image:
            detail=image.crop((336,192,1008,672)).resize((952,680))
            pair.paste(detail,(204,400))
        inp=p(text=[p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)],images=[pair],return_tensors='pt').to('cuda')
        with torch.inference_mode():
            seq=net.generate(**inp,max_new_tokens=260,do_sample=False)
        text=p.decode(seq[0,inp.input_ids.shape[1]:],skip_special_tokens=True).strip()
        print(i,text,flush=True)
        records.append(str(i)+' '+text)
        values=dict(re.findall(r'^(构图|连续|表演)[|｜](符合|不符|待核)[|｜]',text,re.M))
        if len(values)==3 and '不符' not in values.values() and values['构图']=='符合':
            scores.append((list(values.values()).count('待核'),i))
    return min(scores)[1] if scores else 0,'\n'.join(records)


def main(name):
    if not re.fullmatch('set-[a-f0-9]{20}',name):
        raise ValueError('候选编号错误')
    folder=MEDIA/'reframes'/name
    if folder.resolve()!=folder or folder.stat().st_dev!=ROOT.stat().st_dev or ROOT.stat().st_dev==Path('/').stat().st_dev:
        raise ValueError('请检查项目目录')
    result=read(folder/'set.json')
    req=result['request']
    movie,meta,_=locate(req['film'])
    if sha(movie.parent/'shots.json')!=req['manifest']:
        raise ValueError('镜头表已更改')
    files=[MEDIA/meta['board']['folder']/f"frame-{req['shot']:02}.png"]+[folder/f'option-{n}.png' for n in range(1,4)]
    hashes=[req['original']]+[r['sha256'] for r in result['options']]
    grid=Image.new('RGB',(1344,768))
    for i,(f,h) in enumerate(zip(files,hashes,strict=True)):
        if f.resolve()!=f or sha(f)!=h:
            raise ValueError('分镜文件有变动')
        with Image.open(f) as im:
            grid.paste(im.resize((672,384)),(672*(i%2),384*(i//2)))
    dest=folder/'decision.json'
    if dest.exists() and read(dest)['hashes']==hashes and read(dest)['revision']==sha(Path(__file__)):
        print(read(dest)['selected'])
        return
    grid.save(folder/'grid.jpg',quality=94)
    selected,text=choose(grid,req,files)
    tmp=folder/(uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(dict(selected=selected,reason=text,hashes=hashes,revision=sha(Path(__file__))),ensure_ascii=False,indent=2))
    tmp.replace(dest)
    print(selected)

if __name__=='__main__':
    os.umask(0o077)
    main(sys.argv[1])

"""Build a local shot list with the existing Qwen3 language model."""
from pathlib import Path
import fcntl, json,os,re,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from minute_worker import ROOT,MODEL,REV,ready,idle,load

def parse(text,n):
    lines=[line.strip() for line in text.strip().splitlines() if line.strip() and not line.startswith('```')]
    if len(lines)!=3*n:raise ValueError(f'需要 {n*3} 镜，实际 {len(lines)} 镜')
    shots=[]
    for i,line in enumerate(lines):
        fields=[s.strip() for s in line.replace('｜','|').split('|')]
        if len(fields)!=4 or not all(1<len(s)<490 for s in fields) or not re.search('[a-zA-Z]{3}',fields[1]) or not all(re.search('[\u4e00-\u9fff]',fields[k]) for k in (0,2,3)):
            raise ValueError(f'第 {i+1} 镜格式或语言错误')
        shots.append(dict(camera=fields[0],image=fields[1],action=fields[2],audio=fields[3]))
    return shots

def run(folder):
    if ROOT.stat().st_dev==Path('/').stat().st_dev or folder.stat().st_dev!=ROOT.stat().st_dev or not folder.is_relative_to(ROOT/'tmp/storyboard'):
        raise ValueError('请使用项目临时目录')
    req=load(folder/'request.json')
    n=req['count']
    assert n in range(1,5)
    ready()
    lock=(ROOT/'locks/storyboard-8.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['CUDA_VISIBLE_DEVICES']=idle('8')
    start=time.monotonic()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(MODEL/'tokenizer',local_files_only=True,trust_remote_code=False)
    net=AutoModelForCausalLM.from_pretrained(MODEL/'text_encoder',local_files_only=True,use_safetensors=True,trust_remote_code=False,dtype=torch.bfloat16).to('cuda').eval()
    lines=[x.strip() for x in req['story'].splitlines() if x.strip()]
    separate=len(lines)==n and n>1
    tasks=[(line,1) for line in lines] if separate else [(req['story'],n)]
    shots=[]
    for story,count in tasks:
        shots.extend(generate(tok,net,req['role'],story,count))
    result=dict(planning='per_scene' if separate else 'whole',model=MODEL.name+'/text_encoder',revision=REV,shots=shots,seconds=round(time.monotonic()-start,3),gpu=8,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))

def generate(tok,net,role,story,n):
    import torch
    rules=f"""你是单人无对白微电影的分镜导演。把用户故事按事件先后拆成{n}场，每场正好3镜，每镜5秒。总计只输出{n*3}行，不写标题、编号、解释或空行。
每行恰好4项，用三个半角竖线分隔。格式为 中文景别和运镜|英文静态首帧|中文人物动作|中文环境音效
各场之间才可换地点。同一场的三镜地点始终相同，每镜的英文画面与中文动作必须描述同一事件。禁止把转场或赶路写进上一场最后一镜。英文写明场景位置，物品禁止消失。每场第一镜是中景，英文中写明地点、光线、人物位置及关键道具。第二镜是近景或物件细节。第三镜用表情或远景呈现结果。每镜均包含主角或其局部。各镜英文不超过35词，写出拍摄角度与同一地点。首帧定格在动作发生之前，中文动作每镜只做一件事，写清运动方向。第四项只允许简短的声音描述，必须有“声”字，例如海浪声、清脆的铃声、微弱风声；不要在第四项描述画面或动作。第二项只写可见事物。保持关键物品的位置、数量和事件方向，最后一镜必须以故事结尾的事件收尾。尊重原文，不增加人物、服装变化、文本或旁白。
单行格式示范（不沿用示例内容）
中景慢推|Medium view of the woman at a wooden table in a sunlit kitchen, a pear beside a bowl.|她拿起桌上的梨。|窗外树叶的沙沙声。"""
    for attempt in range(2):
        request=json.dumps(dict(故事=story,角色=role,场数=n,总镜头数=n*3),ensure_ascii=False)
        if attempt:request+='\n上次输出格式错误。务必逐行输出，不加编号或解释，每行四项。'+error
        text=tok.apply_chat_template([dict(role='system',content=rules),dict(role='user',content=request)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok(text,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            res=net.generate(**ids,max_new_tokens=320*n+100,do_sample=False,temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
        raw=tok.decode(res[0,ids.input_ids.shape[1]:],skip_special_tokens=True)
        print(raw,flush=True)
        try:
            return parse(raw,n)
        except ValueError as exc:
            error=str(exc)
    else:raise ValueError('分镜规划失败，建议缩短故事或减少场数。'+error)

if __name__=='__main__':
    os.umask(0o077)
    run(Path(sys.argv[1]).resolve())

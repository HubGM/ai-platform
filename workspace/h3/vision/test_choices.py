"""Run the deployed report selector against temporary, independent manifests."""
import ast
from pathlib import Path
import hashlib,json,re,tempfile
from worker import ROOT,MEDIA,read,parse
node=ROOT/'workspace/comfy/ComfyUI-0.48.0/custom_nodes/h3_storyboard/vision_node.py'
assert node.read_bytes()==Path(__file__).with_name('vision_node.py').read_bytes()
func=next(n for n in ast.parse(node.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='select_report')
def digest(data):
    return hashlib.sha256(data).hexdigest()
def output():
    return base
exec(compile(ast.Module(body=[func],type_ignores=[]),str(node),'exec'))
def reject(name,num,error):
    try:
        select_report(name,num)
    except ValueError as exc:
        assert error in str(exc),exc
    else:raise AssertionError('invalid retake accepted')
base=MEDIA
assert select_report('vision-1d14c143dfa9',0)[2]==5
reject('../vision-1d14c143dfa9',0,'编号')
reject('vision-1d14c143dfa9',7,'范围')
with tempfile.TemporaryDirectory(dir=ROOT/'tmp/comfy') as temp:
    base=Path(temp)
    src=read(MEDIA/'vision/vision-1d14c143dfa9/review.json')
    d=base/src['source']
    d.mkdir()
    (d/'h3.mp4').write_bytes(b'fixture')
    src['sha256']=digest(b'fixture')
    raw=(MEDIA/src['source']/'shots.json').read_bytes()
    (d/'shots.json').write_bytes(raw)
    target=base/'vision'/src['report']/'review.json'
    target.parent.mkdir(parents=True)
    src['rows'][5]['result']['机位']['status']='待核'
    target.write_text(json.dumps(src))
    reject('latest',0,'没有明确异常')
    assert select_report('latest',6)[2]==5
    src['rows'][1]['result']['外观']['status']='异常'
    src['rows'][4]['result']['动作']['status']='异常'
    target.write_text(json.dumps(src))
    assert select_report('最新',0)[2]==4
    (d/'shots.json').write_bytes(raw+b' ')
    reject('最新',1,'已更改')
    (d/'shots.json').write_bytes(raw)
    (d/'h3.mp4').write_bytes(b'modified')
    reject('latest',1,'已更改')
text=(ROOT/'logs/h3/vision/control3.log').read_text()
results=[parse(x.split(' ',1)[1]) for x in text.strip().split(' True\n')]
assert len(results)==4 and all(results)
assert results[0]['外观']['status']=='待核' and results[0]['动作']['status']=='异常'
assert results[1]['动作']['status']=='异常' and results[2]['动作']['status']=='通过'
assert results[3]['机位']['status']=='异常'
print('Report validation, no-op, manual/auto priority and control cases passed.')

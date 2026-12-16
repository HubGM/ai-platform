from pathlib import Path
import sys
import ast
import json
sys.path.insert(0,'workspace/storyboard')
from director_worker import parse
tree=ast.parse(Path('workspace/h3/director/director.py').read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='format_shots']
exec(compile(tree,'director.py','exec'))
line='近景推镜|A woman on the pier.|她望向大海。|海浪声。'
for count in range(1,5):
    shots=parse('\n'.join([line]*(3*count)),count)
    frames,script,review=format_shots(shots)
    assert len(frames.splitlines())==len(script.splitlines())==count
    assert review.count('海浪声')==count*3
    assert f'{count*15:02} 秒' in review
for bad in ['',line,'bad\n'*3,('a|b|c|d\n'*3),('近景推镜|镜头|动作|声音\n'*3)]:
    try:parse(bad,1)
    except ValueError:pass
    else:raise AssertionError(bad)
print('Timing, fields and invalid formats tested')

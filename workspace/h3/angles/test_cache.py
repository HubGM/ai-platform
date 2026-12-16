from pathlib import Path
import json,hashlib
root=Path.cwd()
def read(file):return json.loads(file.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def key(obj):return sha(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode())
for name in ['minute-25938487a804','minute-0fec349fb0b4']:
    board=read(root/'outputs/h3/comfyui/storyboards'/name/'board.json')
    for scene in board['scenes']:
        group={k:scene[k] for k in ('line','prompts','seeds')}
        parts=[board['sha256']]
        if 'profile' in board: parts.append(board['profile_sha256'])
        parts.extend([board['worker'],group])
        assert key(parts)==scene['key']
        cache=root/'cache/storyboard/roles'/board['name']/board['sha256']
        files=read(cache/(key(parts)+'.json'))
        assert scene['images']==files
        for h in files:assert sha((cache/(h+'.png')).read_bytes())==h
        if 'profile' in board:
            assert key(parts[:1]+parts[2:])!=key(parts)
            assert key([parts[0],'other']+parts[2:])!=key(parts)
print('Validated single and dual board hashes')

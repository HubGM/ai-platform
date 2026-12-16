"""Build a portable, local-only comparison page. Include normalized previews, no secrets."""
import base64, json, csv
from bench import ROOT, read, sha, save, Path
folder=ROOT/'outputs/h3/experiments'/(ROOT/'logs/h3/steps/latest').read_text().strip()
summary=read(folder/'metrics.json')
items={1:{},2:{}}
for x in summary['runs']:
    path=ROOT/x['output']
    assert sha(path/'h3.mp4')==x['sha256']
    v={k:x[k] for k in ('shot','steps','seed','first_ssim','audio','elapsed_s','gpu','motion')}
    v['blob']=base64.b64encode((path/'h3-vscode.mp4').read_bytes()).decode()
    items[x['shot']][x['steps']]=v
assert all(len(row)==3 for row in items.values())
page=Path(__file__).with_name('compare.html').read_text()
(folder/'compare.html').write_text(page.replace('__DATA__',json.dumps(items,separators=(',',':'))))
print(folder/'compare.html')

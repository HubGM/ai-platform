from metrics import *
out=ROOT/'outputs/h3/experiments/review-20261215'
jobs=[]
for kind,path in [('board',MEDIA/'storyboards'),('film',MEDIA)]:
    for meta in sorted(path.glob('minute-*/board.json' if kind=='board' else '*/h3.mp4')):
        folder=meta.parent
        res=(board_stats if kind=='board' else film_stats)(folder)
        print(folder.name,len(res['rows']),[r['flags'] for r in res['rows'] if r['flags']],res.get('issues',[]),flush=True)
        jobs.append(dict(kind=kind,source=folder.name,**res))
(out/'survey.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2))

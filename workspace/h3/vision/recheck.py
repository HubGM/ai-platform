"""Check the same raw observations using the additional motion measurements."""
from worker import read, locate, MEDIA, sample, Image, ImageOps, SIZE, sha, save_report, parse
import sys,re
name=sys.argv[1]
assert re.fullmatch('vision-[0-9a-f]{12}',name)
dest=MEDIA/'vision'
info=read(dest/name/'review.json')
movie,meta,ref=locate(info['source'])
assert sha(movie)==info['sha256'] and sha(movie.parent/'shots.json')==info['manifest']
for row in info['rows']:
    row['result']=parse(row['raw'])
    assert row['result']
info['original_report']=name
frames=sample(movie,len(info['rows']))
save_report(dest,info,ImageOps.pad(Image.open(ref).convert('RGB'),SIZE),frames)

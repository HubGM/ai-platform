from worker import locate,sample,ROOT
import sys,subprocess,json
movie,info,_=locate(sys.argv[1])
images=sample(movie,len(info['shots']))
out=subprocess.check_output([ROOT/'envs/h3/bin/python','-I','-B',ROOT/'workspace/h3/vision/scale.py'],input=b''.join(im.tobytes() for im in images))
for i,x in enumerate(json.loads(out)):
    print(i+1,x)

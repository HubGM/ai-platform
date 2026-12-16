from pathlib import Path
import ctypes,mmap,os
lib=ctypes.CDLL(None,use_errno=True)
for folder in ['Ref2VA','FL2VA']:
    sizes=[];pages=[]
    for p in sorted(Path('models/MiniMax-H3',folder,'transformer').glob('*.safetensors')):
        with p.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY) as m:
            n=(len(m)+4095)//4096
            v=(ctypes.c_ubyte*n)()
            a=ctypes.addressof(ctypes.c_char.from_buffer(m))
            if lib.mincore(ctypes.c_void_p(a),ctypes.c_size_t(len(m)),v):raise OSError(ctypes.get_errno())
            sizes.append(n);pages.append(bytes(v).count(1))
    print(folder,'cached GiB',round(sum(pages)/262144,1),'of',round(sum(sizes)/262144,1),[round(100*x/n) for x,n in zip(pages,sizes)])

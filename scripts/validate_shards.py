import numpy as np, glob, sys
tot=0
for f in sorted(glob.glob(sys.argv[1]+'/*.bin')):
    h=np.fromfile(f,dtype=np.int32,count=256)
    assert h[0]==20240520 and h[1]==1, f
    n=int(h[2]); t=np.memmap(f,dtype=np.uint16,mode='r',offset=1024,shape=(n,))
    assert t.max()<50257; tot+=n
print('shards',len(glob.glob(sys.argv[1]+'/*.bin')),'tokens',tot)
import tiktoken; e=tiktoken.get_encoding('gpt2')
v=np.memmap(sorted(glob.glob(sys.argv[1]+'/fineweb_val*'))[0],dtype=np.uint16,mode='r',offset=1024)
print('val tokens',len(v)); print(repr(e.decode(v[:120].tolist())))

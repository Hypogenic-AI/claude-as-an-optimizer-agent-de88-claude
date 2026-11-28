"""Split FineWeb val shard into agent-visible validation and held-out test; tokenize WikiText-103 test as OOD eval."""
import numpy as np, os, tiktoken
from datasets import load_dataset
D='datasets/fineweb10B_gpt2'; os.makedirs(D+'/splits',exist_ok=True)
def write(path,toks):
    h=np.zeros(256,dtype=np.int32); h[0]=20240520; h[1]=1; h[2]=len(toks)
    with open(path,'wb') as f: f.write(h.tobytes()); f.write(np.asarray(toks,dtype=np.uint16).tobytes())
v=np.memmap(D+'/fineweb_val_000000.bin',dtype=np.uint16,mode='r',offset=1024)
write(D+'/splits/agent_val_000000.bin', v[:50_000_000])      # agent may look at this
write(D+'/splits/heldout_test_000000.bin', v[50_000_000:])   # NEVER shown to the agent; final reporting only
ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',split='test')
ds.save_to_disk('datasets/wikitext103_test')
e=tiktoken.get_encoding('gpt2'); toks=[]
for t in ds['text']:
    if t.strip(): toks+=e.encode_ordinary(t)
write('datasets/wikitext103_test/wikitext103_test_gpt2.bin',[50256]+toks)
print('wikitext tokens',len(toks))

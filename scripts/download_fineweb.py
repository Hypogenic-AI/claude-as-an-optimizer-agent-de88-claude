import sys
from huggingface_hub import hf_hub_download
n=int(sys.argv[1])
files=["fineweb_val_%06d.bin"%0]+["fineweb_train_%06d.bin"%i for i in range(1,n+1)]
for f in files:
    p=hf_hub_download(repo_id="kjj0/fineweb10B-gpt2",filename=f,repo_type="dataset",local_dir="datasets/fineweb10B_gpt2")
    print("ok",p,flush=True)

import sys,time,numpy as np,torch
from datasets import load_dataset
from tokenizers import Tokenizer
out,tokp=sys.argv[1:3]
t=time.time()
ds=load_dataset("Helsinki-NLP/europarl","en-fr",split="train",cache_dir=out+"/hf")
print(len(ds),time.time()-t,flush=True)
tk=Tokenizer.from_file(tokp); tk.enable_truncation(20); tk.enable_padding(length=20,pad_id=0,pad_token="[PAD]")
ids=np.zeros((len(ds),20),dtype=np.int32); i=0
for b in ds.iter(20000):
    e=tk.encode_batch([r["en"] for r in b["translation"]])
    ids[i:i+len(e)]=[x.ids for x in e]; i+=len(e)
torch.save(torch.from_numpy(ids).long(),out+"/europarl_cache_seqlen20.pt")
print("saved",ids.shape,time.time()-t)

import torch,numpy as np,sys
x=torch.load(sys.argv[1]); print(x.shape)
n=len(x); tr=int(.9*n)
a,b=torch.utils.data.random_split(range(n),[tr,n-tr],generator=torch.Generator().manual_seed(42))
X=x.numpy().astype(np.uint16); v=np.ascontiguousarray(X).view('V40').ravel()
T=set(v[np.array(a.indices)].tolist()); te=np.array(b.indices); d=np.array([z in T for z in v[te].tolist()])
sep_early=(X[te]==0).any(1); L=(X[te]!=0).sum(1)-2
for k in (64,200,500,len(te)): print(k,'dup in train %.2f%%'%(100*d[:k].mean()),'n',d[:k].sum(),'| short (padded) %.1f%%'%(100*sep_early[:k].mean()),'| empty',(L[:k]<=0).sum(),'| <4 tokens',((L[:k]>0)&(L[:k]<4)).sum())
print('unique overall',len(set(v.tolist()))/n)
from tokenizers import Tokenizer
tk=Tokenizer.from_file(sys.argv[2]); 
for i in (0,1,3,5,7): print(i,tk.decode(X[te[i]].tolist()))

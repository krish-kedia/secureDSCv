import sys,time,torch,torch.nn.functional as F
sys.path.insert(0,'.'); torch.set_num_threads(4)
from scripts.model_v3 import *; from scripts.v3_common import *; from scripts.train_securedsc_v3 import per_sentence_ce
from scripts.model_v2 import cumulative_bleu4
R=sys.argv[1]; torch.manual_seed(0)
m=SecureDSCV3(30522); m.load_state_dict(torch.load(R+'/V3_BCH_PI_best.pt',map_location='cpu',weights_only=True)); m.eval()
for p in m.parameters(): p.requires_grad_(False)
x=torch.load(sys.argv[2]); _,te=eval_test_split(x,500); N=24; a,b=te[:N],te[100:100+N]
k=torch.randint(0,2,(N,64)).float()*2-1
with torch.no_grad(): ya,_=m.forward_alice_with_key(a,k,12.); yb,_=m.forward_alice_with_key(b,k,12.)
def acc(q,src=b,y=yb):
    with torch.no_grad(): return (m.forward_bob_with_key(y,q,src[:,:-1]).argmax(-1)==src[:,1:])[src[:,1:]!=0].float().mean().item()
def c4(q):
    t=strip_after_sep(m.autoregressive_decode_with_key(yb,q,20,101),102); S={0,101,102}
    return sum(cumulative_bleu4([w for w in t[i].tolist() if w not in S],[w for w in b[i].tolist() if w not in S]) for i in range(N))/N
print('right key C4 %.3f'%c4(k))
def sent(q):  # noise-free symbols Alice would send for known plaintext a under key q
    s=m.ch_encoder(m.encryptor(m.sem_encoder(a),q,m._key_embedding(q))); return m.sym_rot(s,q,1.)
def attack(lossf,name,steps,restarts=4,lr=.1):
    t=time.time(); best=torch.full((N,),1e9); bk=k.clone()*0
    for r in range(restarts):
        z=(torch.randn(N,64)*.3).requires_grad_(); o=torch.optim.Adam([z],lr)
        for i in range(steps): l=lossf(torch.tanh(z*(1+3*i/steps))); o.zero_grad(); l.sum().backward(); o.step()
        q=torch.sign(z.detach()); 
        with torch.no_grad(): l=lossf(q)
        u=l<best; best[u]=l[u]; bk[u]=q[u]
    e=(bk==k); print(f"{name}: bits {e.float().mean():.3f} exact {e.all(1).float().mean():.3f} next-message C4 {c4(bk):.3f} loss {best.mean():.3f} [{time.time()-t:.0f}s]",flush=True); return bk
mse=lambda q:((sent(q)-ya)**2).mean((1,2)); print('mse at true key %.4f, random key %.4f, 1-bit %.4f'%(mse(k).mean(),mse(torch.sign(torch.randn(N,64))).mean(),mse(torch.cat([-k[:,:1],k[:,1:]],1)).mean()))

with torch.no_grad(): fa=m.sem_encoder(a)
def sentb(q,f):
    return m.sym_rot(m.ch_encoder(m.encryptor(f,q,m._key_embedding(q))),q,1.)
def msei(q,idx): return ((sentb(q,fa[idx])-ya[idx])**2).mean((1,2))
def climb(q,rounds):
    """greedy best single flip, plus random 2-4 bit kicks"""
    q=q.clone(); al=torch.arange(N)
    with torch.no_grad():
        l=msei(q,al)
        for r in range(rounds):
            c=q[:,None].repeat(1,96,1); c[:,torch.arange(64),torch.arange(64)]*=-1
            for j in range(64,96):
                p=torch.rand(N,64).argsort(1)[:,:2+j%2]; c[al[:,None],j,p]=-c[al[:,None],j,p]
            L=msei(c.reshape(-1,64),al.repeat_interleave(96)).view(N,96); v,ix=L.min(1); u=v<l
            q[u]=c[u,ix[u]]; l[u]=v[u]
    return q,l
import sys as _s
mode=_s.argv[3]; torch.manual_seed(int(_s.argv[4])); t=time.time(); B=torch.full((N,),1e9); bk=torch.zeros(N,64); al=torch.arange(N); lim=float(_s.argv[5])
with torch.no_grad(): lt=msei(k,al)
r=0
while time.time()-t<lim:
    if mode=='grad':
        z=(torch.randn(N,64)*.3).requires_grad_(); o=torch.optim.Adam([z],.1)
        for i in range(150):
            l=msei(torch.tanh(z*(1+3*i/150)),al).sum(); o.zero_grad(); l.backward(); o.step()
        q=torch.sign(z.detach())
    else: q=torch.randint(0,2,(N,64)).float()*2-1
    q,l=climb(q,14); u=l<B; B[u]=l[u]; bk[u]=q[u]; r+=1
    e=bk==k; print(f"{mode} restart {r} [{time.time()-t:.0f}s] bits {e.float().mean():.3f} exact {e.all(1).float().mean():.3f} loss {B.mean():.5f} (true {lt.mean():.5f}) at-or-below-true {(B<=lt*1.05).float().mean():.2f} | next msg C4 {c4(bk):.3f}",flush=True)

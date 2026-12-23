import sys,torch,hashlib,numpy as np; sys.path.insert(0,'.'); torch.set_num_threads(6)
from scripts.attack_securedsc_v3 import *
from scripts.v3_common import derive_message_key
M,cache=sys.argv[1:3]
tok,_=load_bert_tokenizer('cloud/tokenizer'); _,s=eval_test_split(torch.load(cache),500)
m=SecureDSCV3(30522); m.load_state_dict(torch.load(M+'/V3_BCH_PI_best.pt',map_location='cpu')); m.eval().requires_grad_(False)
def Q(key,nonce,d):
    out=[]
    for r in (key>0).to(torch.uint8).numpy():
        n=d*d; raw=hashlib.shake_256(b'scramble'+np.packbits(r).tobytes()+nonce.to_bytes(8,'big')).digest(8*n)
        u=(np.frombuffer(raw,dtype=np.uint32).astype(np.float64)+.5)/2**32
        g=np.sqrt(-2*np.log(u[:n]))*np.cos(2*np.pi*u[n:]); q,rr=np.linalg.qr(g.reshape(d,d)); out.append(q*np.sign(np.diag(rr)))
    return torch.tensor(np.stack(out)).float()
torch.manual_seed(0); N=100; src=s[:N]; k=torch.randint(0,2,(N,64)).float()*2-1; mk=derive_message_key(k,1)
with torch.no_grad():
    x=alice_symbols(m,src,mk); sh=x.shape; f=x.reshape(N,-1); d=f.shape[1]; print('symbols',tuple(sh),'dim',d)
    nr=f.norm(dim=1); print('sentence norm mean %.4f std %.4f min %.4f max %.4f'%(nr.mean(),nr.std(),nr.min(),nr.max()))
    q=Q(k,1,d); y=torch.einsum('bij,bj->bi',q,f); noise=torch.randn_like(y)*(f.pow(2).mean()/10**1.2).sqrt()
    dec=lambda qq,mm,yy: bob_c4(m,torch.einsum('bij,bi->bj',qq,yy).reshape(sh),mm,src,tok)
    show=lambda n,v: print(n,round(float(np.mean(v)),4))
    show('no scramble, right key',bob_c4(m,(f+noise).reshape(sh),mk,src,tok))
    show('scramble, right key',dec(q,mk,y+noise))
    k1=k.clone(); k1[:,0]*=-1; show('scramble, 1 bit wrong',dec(Q(k1,1,d),derive_message_key(k1,1),y+noise))
    show('attacker GIVEN neural key, scramble unknown',bob_c4(m,(y+noise).reshape(sh),mk,src,tok))
    show('scramble replayed with wrong nonce',dec(Q(k,2,d),mk,y+noise))

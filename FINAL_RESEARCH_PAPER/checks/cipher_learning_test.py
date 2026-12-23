"""Reduced V3 (real classes, real phases/losses): does Bob learn, and does he need the key?"""
import sys,time,torch,torch.nn.functional as F
sys.path.insert(0,'.'); torch.set_num_threads(2)
from scripts.model_v3 import *; from scripts.train_securedsc_v3 import per_sentence_ce, cross_entropy_loss
name,near,wk,taucap,boot,limit,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]),int(sys.argv[7])
torch.manual_seed(seed); V=27; L=6; B=64; var=name.split('_')[0]
m=SecureDSCV3(V,num_layers=1,target_gap=2.7,eve_floor=3.0); s=m.weight_sched
def small(mod):
    for r in mod.modules():
        if isinstance(r,KeyedGivensRotation): nn.init.normal_(r.angle_net[2].weight,0,.01)
if var!='asis': small(m)
if 'tied' in var: m.decryptor.rot_in.angle_net=m.encryptor.rot_out.angle_net; m.decryptor.rot_out.angle_net=m.encryptor.rot_in.angle_net
if 'sym' in var:  # shared keyed rotation of the 16 channel symbols: exactly invertible by Bob
    m.sym=KeyedGivensRotation(64,16)
    A,Bf=m.forward_alice_with_key,m.forward_bob_with_key
    ce0=m.ch_encoder.forward; cd0=m.ch_decoder.forward; cur={}
    def fa(x,k,snr_db=12.): cur['a']=k; return A(x,k,snr_db)
    def fb(y,k,t): return Bf(m.sym(y,k,-1.),k,t)
    m.forward_alice_with_key=fa; m.forward_bob_with_key=fb; m.ch_encoder.forward=lambda h:m.sym(ce0(h),cur['a'],1.)

ab=[p for n,p in m.named_parameters() if not n.startswith(('eve_','csi_'))]; ev=[p for n,p in m.named_parameters() if n.startswith('eve_')]
so=[p for n,p in m.named_parameters() if n.startswith(('sem_encoder.','sem_decoder.'))]
oa=torch.optim.AdamW(ab,4e-4,betas=(.9,.98),weight_decay=.01); oe=torch.optim.AdamW(ev,4e-4,betas=(.9,.98),weight_decay=.01)
K=lambda n:torch.randint(0,2,(n,64)).float()*2-1
def data(n): x=torch.randint(3,V,(n,L)); x[:,0]=1; return x
def ce(lg,x): return cross_entropy_loss(lg,x[:,1:])
def go(l,o,ps): o.zero_grad(set_to_none=True); m.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(ps,1.); o.step()
t0=time.time(); step=0; eb,ee=[],[]
while time.time()-t0<limit:
    x=data(B); k=K(B); snr=(9.,12.,15.)[step%3]; ph=step%4 if step<boot else 2+step%2
    if ph==0: go(ce(m.sem_decoder(m.sem_encoder(x),x[:,:-1]),x),oa,so)
    elif ph==1:
        ke=m._key_embedding(k); f=m.encryptor(m.sem_encoder(x),k,ke); go(ce(m.sem_decoder(m.decryptor(f,k,ke),x[:,:-1]),x),oa,ab)
    elif ph==2:
        b,e,y,_=m.forward_with_keys(x,x[:,:-1],k,k,snr); w=per_sentence_ce(m.forward_bob_with_key(y,sample_wrong_keys_mixed(k,near),x[:,:-1]),x[:,1:])
        lb,le=ce(b,x),ce(e,x); s.tau_e=min(s.tau_e,taucap); go(s.joint_loss(lb,le,w,wk,3.1),oa,ab); eb.append(lb.item()); ee.append(le.item())
    else:
        with torch.no_grad(): _,yb=m.forward_alice_with_key(x,k,snr)
        go(ce(m.forward_eve(yb,x[:,:-1],K(B)),x),oe,ev)
    step+=1
    if step%200==0 and eb: s.step(sum(eb)/len(eb),sum(ee)/len(ee)); eb,ee=[],[]
    if step%1500==0 or time.time()-t0>=limit:
        m.eval()
        with torch.no_grad():
            x=data(512); k=K(512); y,yb=m.forward_alice_with_key(x,k,12.); r={}
            def flip(n): q=k.clone(); q[torch.arange(512)[:,None],torch.rand(512,64).argsort(1)[:,:n]]*=-1; return q
            for nm,q in (('right',k),('1bit',flip(1)),('4bit',flip(4)),('rand',K(512))): r[nm]=round((m.forward_bob_with_key(y,q,x[:,:-1]).argmax(-1)==x[:,1:]).float().mean().item(),3)
            r['eve']=round((m.forward_eve(yb,x[:,:-1],K(512)).argmax(-1)==x[:,1:]).float().mean().item(),3)
        m.train(); print(f"{name} step {step:5d} tok-acc {r} Lb {lb.item():.2f} Lw {w.mean().item():.2f} Le {le.item():.2f} tau {s.tau_e:.2f} w {s.w_adv:.2f}",flush=True)

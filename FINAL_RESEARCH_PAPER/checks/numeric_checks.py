import sys,math,json,numpy as np,torch
sys.path.insert(0,sys.argv[1]); torch.set_num_threads(4)
import scripts.csi_keygen_v3 as K
from scripts.refine_csi_keygen import *
from scripts.model_v3 import *
print("== 1. raw sign vs learned V2Odd, iid 12dB (200k keys)")
torch.manual_seed(0); kg,_=train_odd_kg(64,1200,512,2e-3,42)
ha,hb,_=CSIKeyGenerator.simulate_csi(50000,64,12.0)
with torch.no_grad(): lk=(kg(ha)==kg(hb)).float().mean().item()
f=lambda h:torch.cat([h.real,h.imag],-1)[:,:64]>0
print(" learned",round(lk*100,3)," RawSign",round((f(ha)==f(hb)).float().mean().item()*100,3)," Borell",round(K.borell_gaussian_sign_agreement(12),3))
print("== 2. NIST on ZERO-entropy source through fresh Toeplitz")
one=np.ones((32000,384),np.float32)
k,_,_,_=K.run_3p_bch_lhl_reconcile(one,one,H_2P,seed=93,decode_bob=False)
r=K.run_full_nist_suite(k); print(" passed",r['tests_passed'],'/',r['total_tests'],{a:b['pass_count'] for a,b in r['tests'].items()})
print("== 3. NIST calibration on CSPRNG, 300 seqs of 100k: fraction p<0.01 (ideal .01)")
rng=np.random.default_rng(1); 
for nm,fn in [('longest_run(M=10^4)',K._nist_longest_run_ones),('monobit',K._nist_monobit),('dft',K._nist_spectral_dft),('runs',K._nist_runs)]:
    p=np.array([fn(rng.integers(0,2,100000,dtype=np.uint8)) for _ in range(300)]); print(' ',nm,(p<.01).mean(),'uniform mean',p.mean().round(3),'distinct p',len(set(p.round(6))))
print("== 4. BCH: correct <=t errors")
for t,n,H in((2,80,H_1P),(6,108,H_2P)):
    ok=0
    for _ in range(500):
        e=np.zeros(n,np.uint8); e[rng.choice(n,rng.integers(0,t+1),replace=False)]=1
        d=bch_decode_single((H@e)&1,t,n); ok+= d is not None and set(d)==set(np.flatnonzero(e))
    print('  t',t,ok,'/500')
print("== 5. Eve loss gradient reaching Alice/Bob key_proj with y_bar DETACHED")
m=SecureDSCV3(vocab_size=200); y=torch.randn(4,20,16); t=torch.randint(1,200,(4,20))
lg=m.forward_eve(y,t[:,:-1],torch.sign(torch.randn(4,64))); lg.mean().backward()
print("  key_proj grad norm",m.key_proj[0].weight.grad.norm().item())
print("== 6. V3 PI replay on recorded V2 losses")
h=json.load(open(sys.argv[1]+'/results/step2/training_history_v2.json')); s=DecoupledAdaptiveWeightScheduler()
w=[s.step(b,e) for b,e in zip(h['loss_bob'],h['loss_eve'])]
print("  w every 10:",[round(x,2) for x in w[::10]],"hinge active epochs",sum(x['err']>0 for x in s.history))
import scipy.special as sp
print("== 7. J0 at claimed distances",{r:round(float(sp.j0(2*math.pi*d)),3) for r,d in {0:.383,.25:.303,.5:.242,.75:.163,.9:.101,.99:.032}.items()})
print("== 8. SEP tail scoring")
from evaluate import bleu_n; from scripts.model_v2 import cumulative_bleu4 as c4
ref="i agree with the honourable member .".split(); print("  perfect",c4(ref,ref)," perfect+12 junk tokens after SEP",round(c4(ref+['x']*12,ref),3))

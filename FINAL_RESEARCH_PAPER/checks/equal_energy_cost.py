import sys,torch,numpy as np; sys.path.insert(0,'.'); torch.set_num_threads(2)
from scripts.attack_securedsc_v3 import *
M,cache,snr,seeds=sys.argv[1],sys.argv[2],float(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')]
tok,_=load_bert_tokenizer('cloud/tokenizer'); tr,s=eval_test_split(torch.load(cache),500)
m=SecureDSCV3(30522); m.load_state_dict(torch.load(M+'/V3_BCH_PI_best.pt',map_location='cpu')); m.eval().requires_grad_(False)
torch.manual_seed(0); m.calibrate_scramble(tr[:1000]); m.scramble=False; D=[]
for sd in seeds:
    torch.manual_seed(1000+sd); P,S=[],[]
    for i in range(0,500,100):
        r=s[i:i+100]; k=random_keys(100,64,torch.device('cpu')); x=alice_symbols(m,r,k); u=m.equal_energy(x); e=torch.randn_like(x)
        n=lambda z: z+e*(z.pow(2).mean()/10**(snr/10)).sqrt()   # same noise pattern, exact SNR for both
        P+=bob_c4(m,n(x),k,r,tok); S+=bob_c4(m,n(u),k,r,tok)
    P,S=np.array(P),np.array(S); D.append(S-P); ln=(s!=0).sum(1).numpy(); q=ln>=np.median(ln); d=S-P
    print('%g dB seed %d as is %.4f equal %.4f diff %+.4f | long %+.4f short %+.4f'%(snr,sd,P.mean(),S.mean(),d.mean(),d[q].mean(),d[~q].mean()),flush=True)
d=np.mean(D,0); print('TOTAL %g dB diff %+.4f +- %.4f (se over sentences)'%(snr,d.mean(),d.std()/len(d)**.5))

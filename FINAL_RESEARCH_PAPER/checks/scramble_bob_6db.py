import sys,torch,numpy as np; sys.path.insert(0,'.'); torch.set_num_threads(2)
from scripts.attack_securedsc_v3 import *
from scripts.v3_common import *
M,cache,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
tok,_=load_bert_tokenizer('cloud/tokenizer'); _,s=eval_test_split(torch.load(cache),500)
m=SecureDSCV3(30522); m.load_state_dict(torch.load(M+'/V3_BCH_PI_best.pt',map_location='cpu')); m.eval().requires_grad_(False); m.calibrate_scramble(s[:200])
torch.manual_seed(100+seed); P,S=[],[]
for i in range(0,500,100):
    r=s[i:i+100]; k=random_keys(100,64,torch.device('cpu')); mk=derive_message_key(k,1)
    m.scramble=False
    with torch.no_grad(): P+=bob_c4(m,m.forward_alice_with_key(r,mk,6.)[0],mk,r,tok)
    m.scramble=True
    with torch.no_grad(): S+=bob_c4(m,m.forward_alice_with_key(r,k,6.)[0],k,r,tok)
P,S=np.array(P),np.array(S); d=S-P; print('6dB seed',seed,'plain %.4f scramble %.4f diff %.4f +- %.4f (se)'%(P.mean(),S.mean(),d.mean(),d.std()/len(d)**.5))

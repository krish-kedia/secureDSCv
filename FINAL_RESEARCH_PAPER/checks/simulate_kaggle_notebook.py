# Executes the real notebook cells with /kaggle redirected and CUDA checks stubbed (CPU, 1 process)
import json,sys,os
root,nbp=sys.argv[1:3]; os.environ['MPLBACKEND']='Agg'
import torch
torch.cuda.is_available=lambda:True; torch.cuda.device_count=lambda:1; torch.cuda.get_device_name=lambda i:'stub'
g={'__name__':'__main__'}
for c in json.load(open(nbp))['cells']:
    if c['cell_type']!='code': continue
    s=''.join(c['source']).replace('/kaggle',root).replace("BATCH_SIZE = 1024","BATCH_SIZE = 64").replace("MICRO_BATCH = 256","MICRO_BATCH = 32")
    exec(compile(s,'cell','exec'),g)

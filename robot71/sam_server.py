import sys,os,json,time
from pathlib import Path
real=os.dup(1);os.dup2(2,1);ans=os.fdopen(real,'w')
root=Path(__file__).resolve().parents[1]/'stereo';src=root/'.see/src/third_party/sam3'
sys.path.insert(0,str(src))
import torch,numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 model=build_sam3_image_model(checkpoint_path=str(root/'.seg/sam3.pt'),load_from_HF=False,bpe_path=str(src/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'))
 proc=Sam3Processor(model,confidence_threshold=.35)
 print('ready',file=ans,flush=True)
 for line in sys.stdin:
  q=json.loads(line);t=time.perf_counter();n=[]
  for e in 'LR':
   st=proc.set_text_prompt(state=proc.set_image(Image.open(q['out']+e+'.png').convert('RGB')),prompt='glass')
   m=st['masks'].reshape(-1,768,1280).cpu().numpy()>0;s=st['scores'].float().cpu().numpy().ravel();keep=[]
   for i in np.argsort(-s):
    if m[i].sum()>150 and all((m[i]&m[j]).sum()<.55*(m[i]|m[j]).sum() for j in keep):keep.append(i)
   np.savez_compressed(q['out']+e+'sam.npz',m=np.packbits(m[keep],axis=-1),s=s[keep]);n.append(len(keep))
  torch.cuda.synchronize();print(json.dumps(dict(sec=time.perf_counter()-t,n=n)),file=ans,flush=True)

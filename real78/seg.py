"""SAM3 text segmentation of TTD. Frozen prompts/thresholds from simulation. python seg.py scene..."""
import sys,time,json
from pathlib import Path
A=Path(__file__).resolve().parent;root=A.parent/'stereo';src=root/'.see/src/third_party/sam3';sys.path.insert(0,str(src))
import torch,numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 pr=Sam3Processor(build_sam3_image_model(checkpoint_path=str(root/'.seg/sam3.pt'),load_from_HF=False,bpe_path=str(src/'sam3/assets/bpe_simple_vocab_16e6.txt.gz')),confidence_threshold=.35)
 for s in sys.argv[1:]:
  for k in range(150):
   for e,c in zip('LR',('left','right')):
    f=A/f'sam/{s}_{k:03}{e}.npz'
    if f.exists():continue
    im=Image.open(A/f'ttd/D/{s}_tablecloth/images/{c}_camera/img_{k:06}.png').convert('RGB');W,H=im.size
    torch.cuda.synchronize();t=time.perf_counter();st=pr.set_image(im);o={}
    for n,p in(('g','glass'),('b','glass beaker')):
     st=pr.set_text_prompt(state=st,prompt=p);m=st['masks'].reshape(-1,H,W).cpu().numpy()>0;q=st['scores'].float().cpu().numpy().ravel();K=[]
     for i in np.argsort(-q):
      if m[i].sum()>150 and all((m[i]&m[j]).sum()<.55*(m[i]|m[j]).sum() for j in K):K.append(i)
     o['m'+n]=np.packbits(m[K],axis=-1);o['s'+n]=q[K]
    o['t']=time.perf_counter()-t;np.savez_compressed(f,**o)
  print(s,'done',flush=True)

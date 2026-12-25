"""idle timing: SAM3 one prompt both eyes on 40 pairs, then 1..8 frame fusion single process"""
import sys,json,time
from pathlib import Path
A=Path(__file__).resolve().parent;root=A.parent/'stereo';src=root/'.see/src/third_party/sam3';sys.path.insert(0,str(src))
import torch,numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
o=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 pr=Sam3Processor(build_sam3_image_model(checkpoint_path=str(root/'.seg/sam3.pt'),load_from_HF=False,bpe_path=str(src/'sam3/assets/bpe_simple_vocab_16e6.txt.gz')),confidence_threshold=.35)
 for j in range(44):
  s=['checkered','flowered','plain','without'][j%4];im=[Image.open(A/f'ttd/D/{s}_tablecloth/images/{c}_camera/img_{j*3:06}.png').convert('RGB') for c in('left','right')];torch.cuda.synchronize();t=time.perf_counter()
  for i in im:
   st=pr.set_text_prompt(state=pr.set_image(i),prompt='glass');m=st['masks'].reshape(-1,768,1024).cpu().numpy()>0;q=st['scores'].float().cpu().numpy().ravel();K=[]
   for x in np.argsort(-q):
    if m[x].sum()>150 and all((m[x]&m[y]).sum()<.55*(m[x]|m[y]).sum() for y in K):K.append(x)
  if j>3:o.append(time.perf_counter()-t)
print('SAM both eyes ms',[round(1e3*np.percentile(o,p)) for p in(50,95)])

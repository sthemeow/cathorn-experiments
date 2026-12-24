"""SAM3 text+boxes, keeps every instance. jobs.json: [id,eye,boxes]"""
from pathlib import Path
import sys,time,json,torch,numpy as np
from PIL import Image
src=Path('.see/src/third_party/sam3').resolve();sys.path.insert(0,str(src))
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
p=Path(sys.argv[1]);jobs=json.load(open(p/'jobs.json'));(p/'box').mkdir(exist_ok=True)
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 model=build_sam3_image_model(checkpoint_path='.seg/sam3.pt',load_from_HF=False,bpe_path=str(src/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'))
 proc=Sam3Processor(model,confidence_threshold=.15)
 for n,(k,e,bb) in enumerate(jobs):
  f=p/'box'/f'{n}.npz'
  if f.exists() or n%3!=int(sys.argv[2]):continue
  t=time.perf_counter();im=Image.open(p/f"{k}_{'left' if e=='L' else 'right'}.png").convert('RGB');w,h=im.size;st=proc.set_image(im);geo=model._get_dummy_prompt()
  for x,y,r,b,_ in bb:geo.append_boxes(torch.tensor([(x+r)/2/w,(y+b)/2/h,(r-x)/w,(b-y)/h],device='cuda',dtype=torch.float32).view(1,1,4),torch.ones((1,1),device='cuda',dtype=torch.bool))
  st['geometric_prompt']=geo;M=[];S=[];P=[]
  for prompt in('glass beaker','glass'):
   q=proc.set_text_prompt(state=st,prompt=prompt);m=q['masks'].reshape(-1,h,w).cpu().numpy()>0;M.append(m);S+=q['scores'].float().flatten().tolist();P+=[prompt]*len(m)
  torch.cuda.synchronize();np.savez_compressed(f,m=np.packbits(np.concatenate(M),axis=-1),s=S,p=P,sec=time.perf_counter()-t)
print('done',len(jobs))

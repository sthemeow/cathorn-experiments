import sys,os
sys.path[:0]=['deps','../stereo/.see/src/third_party/grounded_sam2']
from pathlib import Path
import cv2,torch,torchvision,numpy as np,json,time
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
sys.path[:0]=['../stereo/.see/src/third_party/sam3','../stereo/.see/src/third_party']

from PIL import Image
src=Path('../stereo/run72')
out=Path('../stereo/run72')
proc=AutoProcessor.from_pretrained('./dino',local_files_only=True)
det=AutoModelForZeroShotObjectDetection.from_pretrained('./dino',local_files_only=True).to('cuda').eval()
prompt='glass flask. graduated cylinder. glass bottle. glass beaker.'
@torch.inference_mode()
def one(path):
 im=Image.open(path).convert('RGB');a=np.array(im);h,w=a.shape[:2]
 data=proc(images=im,text=prompt,return_tensors='pt').to('cuda')
 res=proc.post_process_grounded_object_detection(det(**data),data.input_ids,threshold=.20,text_threshold=.2,target_sizes=[(h,w)])[0]
 keep=torchvision.ops.nms(res['boxes'],res['scores'],.5)
 masks=[];boxes=[]
 for j in keep[:10]:
  box=res['boxes'][j].cpu().numpy().clip([0,0,0,0],[w,h,w,h]);x,y,u,v=box;dx=(u-x)*.25;dy=(v-y)*.25
  if dx<2 or dy<2 or (u-x)*(v-y)>.7*h*w:continue
  boxes.append([*box,float(res['scores'][j])])
 return np.array(boxes).reshape(-1,5)
for k in [json.loads(l)['id'] for l in open(src/'frames.jsonl')]:
 start=time.perf_counter()
 l,r=[one(src/(k+'_'+eye+'.png')) for eye in ['left','right']]
 torch.cuda.synchronize();dt=time.perf_counter()-start
 np.savez(out/(k+'.npz'),lb=l,rb=r,seconds=dt)
 print(k,len(l),len(r),dt,flush=True)

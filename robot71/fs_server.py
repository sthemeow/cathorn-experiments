import sys,os,json,time
from pathlib import Path
real=os.dup(1);os.dup2(2,1);ans=os.fdopen(real,'w')
BASE=Path(__file__).resolve().parents[1]/'stereo/.fs'
sys.path.insert(0,str(BASE/'FoundationStereo'));os.environ['TORCH_HOME']=str(BASE/'torch');os.environ['XDG_CACHE_HOME']=str(BASE/'xdg')
import numpy as np,torch
from PIL import Image
from omegaconf import OmegaConf
from core.foundation_stereo import FoundationStereo
cfg=OmegaConf.load(BASE/'weights/11-33-40/cfg.yaml');model=FoundationStereo(cfg)
model.load_state_dict(torch.load(BASE/'weights/11-33-40/model_best_bp2.pth',map_location='cpu',weights_only=False)['model'],strict=True)
model.cuda().eval();print('ready',file=ans,flush=True)
with torch.inference_mode():
 for line in sys.stdin:
  q=json.loads(line);t=time.perf_counter()
  im=[np.array(Image.open(q['out']+e+'.png').convert('RGB')) for e in 'LR'];g=Path(q['out']+'grey.npz')
  if q.get('grey') and g.exists():
   for i,m in enumerate(np.unpackbits(np.load(g)['m'],axis=-1)):im[i][m>0]=127
  a=[torch.from_numpy(x).permute(2,0,1)[None].cuda().float() for x in im]
  with torch.autocast('cuda',dtype=torch.float16):d=model.forward(*a,iters=cfg.valid_iters,test_mode=True)
  np.save(q['out']+('fsgray' if q.get('grey') else 'fs')+'.npy',d.float()[0,0].cpu().numpy().astype('float16'))
  print(json.dumps(dict(sec=time.perf_counter()-t)),file=ans,flush=True)

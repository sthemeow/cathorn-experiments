"""FoundationStereo on every 5th TTD pair: raw, and with the picked SAM vessels painted grey. picks from picks.npz dir (geo side)."""
import sys,os,json,time
from pathlib import Path
A=Path(__file__).resolve().parent;BASE=A.parent/'stereo/.fs';sys.path.insert(0,str(BASE/'FoundationStereo'));os.environ['TORCH_HOME']=str(BASE/'torch');os.environ['XDG_CACHE_HOME']=str(BASE/'xdg')
import numpy as np,torch
from PIL import Image
from omegaconf import OmegaConf
from core.foundation_stereo import FoundationStereo
cfg=OmegaConf.load(BASE/'weights/11-33-40/cfg.yaml');model=FoundationStereo(cfg)
model.load_state_dict(torch.load(BASE/'weights/11-33-40/model_best_bp2.pth',map_location='cpu',weights_only=False)['model'],strict=True);model.cuda().eval();T={}
with torch.inference_mode():
 for f in sorted((A/'fs').glob('*_fill.npz')):
  n=f.name[:-9];s,k=n.split('_');im=[np.array(Image.open(A/f'ttd/D/{s}_tablecloth/images/{c}_camera/img_{int(k):06}.png').convert('RGB')) for c in('left','right')];z=np.unpackbits(np.load(f)['m'],axis=-1)>0
  for g in(0,1):
   o=A/f'fs/{n}_{g}.npy'
   if o.exists():continue
   if g:
    for x,m in zip(im,z):x[m]=127
   t=time.perf_counter();a=[torch.from_numpy(x).permute(2,0,1)[None].cuda().float() for x in im]
   with torch.autocast('cuda',dtype=torch.float16):d=model.forward(*a,iters=cfg.valid_iters,test_mode=True)
   d=d.float()[0,0].cpu().numpy();T[f'{n}_{g}']=time.perf_counter()-t;np.save(o,d.astype('float16'))
json.dump(T,open(A/'fs/time.json','w'));print('done',len(T),np.median(list(T.values())))

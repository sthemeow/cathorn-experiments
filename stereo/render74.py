"""Paired layouts: clean vs. three opaque distractors. python render74.py OUT N SEED"""
import sys,json,time,numpy as np
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
import render72 as q
from render72 import mi,T,unit,capture
out=Path(sys.argv[1]);n=int(sys.argv[2]);seed=int(sys.argv[3]);out.mkdir(parents=True);(out/'gpu').mkdir()
GLASS=list(q.OBJECTS);KINDS=['steel','ceramic','plastic','mirror'];real=mi.load_dict;TOP=.7728
def parts(k,x,y,r,h):
 if k=='mirror':return {'D_mirror_a':dict(type='sphere',center=[x,y,TOP+r],radius=r,bsdf=dict(type='conductor',material='Cr'))}
 b={'steel':dict(type='roughconductor',material='Cr',alpha=.12),'ceramic':dict(type='plastic',diffuse_reflectance=dict(type='rgb',value=.8)),'plastic':dict(type='plastic',diffuse_reflectance=dict(type='rgb',value=[.05,.16,.5]))}[k]
 b=dict(type='twosided',bsdf=b);z=TOP+.0003;P=[(r,z,z+h)]+([(r*.4,z+h,z+h+.03)] if k=='plastic' else []);o={}
 for i,(s,a,c) in enumerate(P):
  o[f'D_{k}_{i}s']=dict(type='cylinder',p0=[x,y,a],p1=[x,y,c],radius=s,bsdf=b)
  o[f'D_{k}_{i}t']=dict(type='disk',to_world=T().translate([x,y,c]).scale([s,s,1]),bsdf=b)
 return o
rand=np.random.default_rng(seed)
a=SimpleNamespace(fx=500.,baseline=.08,width=640,height=384,spp=16)
for i in range(n):
 dist=float(rand.uniform(.5,1.02));angle=int(rand.integers(-42,43))
 q.positions=rand.permutation([[x,rand.uniform(-.09,.09)] for x in(.12,.27,.42)]).tolist()
 D=[];used=[(*p,.045) for p in q.positions]
 while len(D)<3:
  r,h=rand.uniform(.022,.038),rand.uniform(.07,.15);x,y=rand.uniform(-.02,.56),rand.uniform(-.17,.2)
  if all(np.hypot(x-u,y-v)>r+s+.008 for u,v,s in used):used.append((x,y,r));D.append([x,y,r,h])
 kinds=rand.permutation(KINDS)[:3].tolist();th=np.radians(angle)
 f=unit(np.array([-.63*np.sin(th),.63*np.cos(th),-.225]));c=np.array([.27,0,.895])-dist*f;right=unit(np.cross(f,[0,0,1]))
 for cond in('clean','clutter'):
  t=time.perf_counter();extra={}
  if cond=='clutter':
   for k,d in zip(kinds,D):extra|=parts(k,*d)
  q.OBJECTS=GLASS
  mi.load_dict=lambda d:real(d|extra if d.get('type')=='scene' else d)
  try:scene=q.build_scene(seed+i)
  finally:mi.load_dict=real
  ids=GLASS+list(extra);k=f'layout{i:02}_{cond}'
  row=dict(id=k,layout=i,cond=cond,fx=500.,baseline_m=.08,width=640,height=384,spp=16,seed=seed+i,positions=q.positions,distractors=[[x,*d] for x,d in zip(kinds,D)] if extra else [],range_m=dist,angle=angle)
  for j,(side,label) in enumerate([('left','mask'),('right','mask_right')]):
   q.OBJECTS=ids
   rgb,m,_=capture(scene,c+(j-.5)*right*.08,f,right,a,seed+i*2+j)
   m=np.asarray(m);idm=np.where(m<=3,m,0).astype('uint8')
   for v,name in enumerate(ids[3:],4):idm[m==v]=4+KINDS.index(name.split('_')[1])
   rgb.save(out/f'{k}_{side}.png');Image.fromarray(np.where(idm<4,idm,0).astype('uint8')).save(out/f'{k}_{label}.png');Image.fromarray(idm).save(out/f'{k}_id_{side}.png')
   row[side]=f'{k}_{side}.png';row[label]=f'{k}_{label}.png'
  row['render_s']=time.perf_counter()-t
  with (out/'frames.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')

import sys,json,time,re
sys.argv=[sys.argv[0]]
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=(root/'stereo/render70.py').read_text().replace('Path(__file__).resolve().parent','Path("%s/stereo")'%root)
exec(src.split('def unit(v)')[0])
import numpy as np
from cam import *
def scene_for(s):
 global OBJECTS,positions
 OBJECTS=s['objects'];positions=[[x/1000,y/1000] for x,y in s['xy']]
 return build_scene(s['seed'])
def shot(scene,objs,P,R,out,seed,spp):
 for i,(o,e) in enumerate(zip(eyes(np.array(P),np.array(R)),'LR')):
  o=o/1000;fw=R[:,2]
  sensor=mi.load_dict(dict(type='perspective',fov_axis='x',fov=float(np.degrees(2*np.arctan(W/2/F))),near_clip=.001,
    to_world=T().look_at(origin=o.tolist(),target=(o+fw).tolist(),up=(-R[:,1]).tolist()),
    film=dict(type='hdrfilm',width=W,height=H,rfilter=dict(type='box'))))
  lin=np.asarray(mi.render(scene,sensor=sensor,spp=spp,seed=seed*2+i))
  Image.fromarray(np.uint8(255*np.clip(lin,0,1)**(1/2.2))).save(out+e+'.png',compress_level=1)
  y,x=np.mgrid[:H,:W]
  rays,_=sensor.sample_ray(0,.5,mi.Point2f(((x.ravel()+.5)/W).astype('f'),((y.ravel()+.5)/H).astype('f')),mi.Point2f(.5))
  d=np.asarray(rays.d);d=d if d.shape[0]==3 else d.T
  assert abs(d[:,W-1]@R[:,0]-np.sin(np.arctan((W/2-.5)/F))*0-d[:,W-1]@R[:,0])<1 and d[:,W-1]@R[:,0]>0 and d[:,-1]@R[:,1]>0
  hit=scene.ray_intersect(rays);m=np.zeros(W*H,'uint8')
  for sh in scene.shapes():
   if sh.id() in objs:m[np.asarray(hit.shape==sh)]=objs.index(sh.id())+1
  Image.fromarray(m.reshape(H,W)).save(out+e+'gt.png')
cache={}
print('ready',flush=True)
for line in sys.stdin:
 q=json.loads(line);t=time.perf_counter()
 if q['scene']['id'] not in cache:
  if len(cache)>40:cache.clear()
  cache[q['scene']['id']]=scene_for(q['scene'])
 shot(cache[q['scene']['id']],q['scene']['objects'],q['P'],rot(q['pry']),q['out'],q['seed'],q.get('spp',32))
 print(json.dumps(dict(sec=time.perf_counter()-t)),flush=True)

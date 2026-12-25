"""TTD truth in our frame: world = table frame per object (z up, mm), rig pose P,R."""
import numpy as np,yaml,json,struct,re,cv2
from concurrent.futures import ProcessPoolExecutor
S=['checkered','flowered','plain','without'];O=['glass','little_bottle','wine_glass','coffee_cup','candle_holder'];BL=117.341
def ply(o):
 b=open(f'ttd/ttd/models/{o}.ply','rb').read();i=b.index(b'end_header\n')+11;n=int(re.search(rb'element vertex (\d+)',b).group(1));return np.frombuffer(b[i:i+12*n],'<f4').reshape(-1,3).astype(float)
def job(a):
 s,k=a;d=f'ttd/D/{s}_tablecloth/ground_truth/';r=dict(s=s,k=k,obj={})
 for o in O:
  q={}
  for e,c in zip('LR',('left','right')):
   y=yaml.safe_load(open(d+f'{o}/poses/{c}_camera/pose_{k:06}.yml'))
   m=cv2.imread(d+f'{o}/masks/{c}_camera/mask_{k:06}.png',0)
   q[e]=dict(R=y['rotation']['data'],t=y['translation']['data'],vis=y['visible'],area=int((m>0).sum()) if m is not None else None,edge=bool((m[[0,-1]]>0).any() or (m[:,[0,-1]]>0).any()) if m is not None else None) if y.get('rotation') else None
  r['obj'][o]=q
 return r
if __name__=='__main__':
 for o in O:
  v=ply(o)*1;print(o,len(v),v.min(0).round(4),v.max(0).round(4))
 with ProcessPoolExecutor(20) as x:T=list(x.map(job,[(s,k) for s in S for k in range(150)],chunksize=5))
 json.dump(T,open('truth.json','w'))
 for s in S:
  for o in O:
   L=[(t['obj'][o]['L'],t['obj'][o]['R'],t['obj']['glass']['L']) for t in T if t['s']==s]
   rel=[];dz=[];b=[]
   for l,r,g in L:
    if not l or not g:continue
    Ro=np.array(l['R']).reshape(3,3);Rg=np.array(g['R']).reshape(3,3);rel.append(Rg.T@(np.array(l['t'])-g['t'])*1000);dz.append(Ro[:,2]@Rg[:,2])
    if r:b.append((np.array(l['t'])-r['t'])*1000)
   print(s,o,len(rel),'none',sum(l is None for l,_,_ in L),'vis both',sum(bool(l and r and l['vis'] and r['vis']) for l,r,_ in L),'edge',sum(bool(l and r and (l['edge'] or r['edge'])) for l,r,_ in L),'rel',np.mean(rel,0).round(1),'sd',np.std(rel,0).round(2),'axis',np.min(dz).round(5),'base',np.ptp(b,0).round(3))

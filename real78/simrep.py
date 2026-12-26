"""Recorded CV-013 formal frames (200 trajectories), same images and poses, association old vs new."""
import os,sys;os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');A=os.path.dirname(os.path.abspath(__file__));os.chdir(A+'/../sim76');sys.path[0]=os.getcwd()
import json,time,glob,numpy as np,cv2,est,est2,shapes
from cam import *
from concurrent.futures import ProcessPoolExecutor
src=open('loop.py').read();exec(src[src.index('def pick('):src.index('mod=None')])
t=open(A+'/track.py').read();exec(t[t.index('PAR='):t.index('def windows(')])
def load(p):z=np.load(p+'sam.npz');return np.unpackbits(z['m'],axis=-1)[:,:H,:W].astype(bool) if len(z['m']) else np.zeros((0,H,W),bool)
def run(a):
 r0,new=a;s=r0['s'];g=shapes.truth(s)[0];tab=float(772.7606+.2+np.random.default_rng(s['seed']+7).normal());ep=dict(last=None);obs=[];pv=None;o=[]
 for f in r0['track']:
  P=np.array(f['P']);R=rot(f['pry'])
  if ep['last'] is None:ep['click']=project(g,P,R,0)[0][0]
  M=(load(f['img']+'L'),load(f['img']+'R'));t=time.perf_counter();ms,why=pick2(ep,M,P,R) if new else pick(ep,M,P,R);dt=time.perf_counter()-t;fr=dict(why=why,ms=dt*1e3)
  if ms:fr['iou']=min(float((m&q).sum()/(m|q).sum()) for m,q in zip(ms,[cv2.imread(f['img']+e+'gt.png',0)==1 for e in 'LR']))
  if ms and ep['last'] and any(est.clipped(x) for x in ms):fr['why']='cropped';ms=None
  if ms:
   try:
    a0=est.axis(ms,P,R)
    if a0['ok']:
     r,pv2=est2.solve(obs+[(P,R,[est.outline(x) for x in ms])],ep['last'] or a0,pv,tab);q=np.array(r['g'])
     if np.isfinite(q).all() and np.linalg.norm(q-P)<2000 and (q-P)@R[:,2]>50:
      pv=pv2;obs.append((P,R,[est.outline(x) for x in ms]));ep['last']=r;X=np.r_[r['g'][:2],(r['zb']+r['zt'])/2];ep['off']=[(lambda x,y,w,h:np.array([x+w/2,y+h/2]))(*est.bb(m))-project(X,P,R,i)[0][0] for i,m in enumerate(ms)]
      if new:remember(ep,ms,r,pv,P,R)
   except (np.linalg.LinAlgError,ValueError,FloatingPointError) as x:fr['why']='solver'
  o.append(fr)
 return dict(scene=r0['scene'],cond=r0['cond'],m='new' if new else 'old',err=float(np.linalg.norm(np.array(ep['last']['g'])-g)) if ep['last'] else None,used=len(obs),f=o)
if __name__=='__main__':
 L=[r for f in sorted(glob.glob('test/b*/result.json')) for r in json.load(open(f)) if r['method']=='robust']
 with ProcessPoolExecutor(12) as x:O=list(x.map(run,[(r,n) for r in L for n in(0,1)]))
 json.dump(O,open(A+'/g/track_sim.json','w'))
 for c in('normal','unseen','occluded','tilted'):
  for m in('old','new'):
   q=[r for r in O if r['cond']==c and r['m']==m];e=np.array([r['err'] if r['err'] is not None else np.inf for r in q]);F=[f for r in q for f in r['f']];print(c,m,len(q),'med %.2f p90 %.2f max %.1f'%(np.median(e),np.percentile(e,90),e.max()),'<=5',(e<=5).sum(),'wrong',sum(f.get('iou',1)<.3 for f in F),'gate/nopair',sum(f['why'] in('shape_gate','no_pair','track_lost') for f in F),'/',len(F))

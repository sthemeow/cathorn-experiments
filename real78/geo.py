"""Frozen sim76 estimators on TTD. python geo.py single|seq [limit]. Truth: click in the first frame, camera pose, scoring."""
import os,sys,json,time;os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,cv2
from cam import *
sys.path.append('../sim76');import est,est2
from prep import S,O,ply
from concurrent.futures import ProcessPoolExecutor
src=open('../sim76/loop.py').read();exec(src[src.index('def pick('):src.index('mod=None')])
HT={o:ply(o)[:,2].max() for o in O};HT['little_bottle']+=0
import json as _j;T={(t['s'],t['k']):t['obj'] for t in _j.load(open('truth.json'))}
def pose(q):
 Rr=np.array(q['L']['R']).reshape(3,3).T;t=np.array(q['L']['t'])*1000;return -Rr@t+B/2*Rr[:,0],Rr
def unp(z,n,th):
 m=z['m'+n][z['s'+n]>=th];return np.unpackbits(m,axis=-1)[:,:,:W].astype(bool) if len(m) else np.zeros((0,H,W),bool)
def masks(s,k,o,src):
 if src=='ref':return tuple((cv2.imread(f'ttd/D/{s}_tablecloth/ground_truth/{o}/masks/{c}_camera/mask_{k:06}.png',0)>0)[None] for c in('left','right'))
 n,th=dict(g35=('g',.35),b60=('b',.6))[src];return tuple(unp(np.load(f'sam/{s}_{k:03}{e}.npz'),n,th) for e in 'LR')
def ref(s,k,o):return [m[0] for m in masks(s,k,o,'ref')]
def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))
def plaus(r,P,R):
 g=np.array(r.get('g',[0,0,0]));return r['ok'] and np.isfinite(g).all() and np.linalg.norm(g-P)<=2000 and (g-P)@R[:,2]>=50
def err(r,o,P,R):
 g=np.array([0,0,.35*HT[o]]);d=np.array(r['g'])-g;f=(g-P)/np.linalg.norm(g-P);h=np.r_[f[:2],0];h/=np.linalg.norm(h);l=np.cross(h,[0,0,1.])
 return dict(e=float(np.linalg.norm(d)),along=float(d@h),lat=float(d@l),height=float(d[2]),ray=float(d@f),h=float(r['zt']-r['zb']),diam=r['diam'],hyp=r.get('hyp',''))
def solve1(m,ms,P,R,o):
 a=est.axis(ms,P,R)
 if m=='axis' or not a['ok']:return a
 ob=(P,R,[est.outline(x) for x in ms])
 if m=='nocad1':return est.nocad([ob],a,ms,P,R)[0]
 return est2.solve([ob],a,None,0.)[0]
def single(a):
 s,k=a;out=[]
 for o in O:
  q=T[s,k][o];P,R=pose(q);g=np.array([0,0,.35*HT[o]]);G=ref(s,k,o);base=dict(s=s,k=k,o=o,vis=bool(q['L']['vis'] and q['R']['vis']),edge=q['L']['edge'] or q['R']['edge'],dist=float(np.linalg.norm(g-P)),roll=float(pry(R)[1]),pitch=float(pry(R)[0]))
  for sc in('g35','b60','ref'):
   ms,why=pick(dict(last=None,click=project(g,P,R,0)[0][0]),masks(s,k,o,sc),P,R);b=dict(base,src=sc,iou=[iou(x,y) for x,y in zip(ms,G)] if ms else None)
   for m in('axis','nocad1','robust'):
    t=time.perf_counter()
    try:r=solve1(m,ms,P,R,o) if ms else dict(ok=False,reason=why)
    except (np.linalg.LinAlgError,ValueError,FloatingPointError,IndexError) as x:r=dict(ok=False,reason='solver '+str(x)[:40])
    dt=time.perf_counter()-t
    if r['ok'] and not plaus(r,P,R):r=dict(ok=False,reason='implausible')
    out.append(dict(b,m=m,ms=dt*1e3,ok=r['ok'],reason=r.get('reason',''),**(err(r,o,P,R) if r['ok'] else {})))
 return out
def seq(a):
 s,o,w,sc=a;ks=[k for k in range(150) if T[s,k][o]['L']['vis'] and T[s,k][o]['R']['vis']][w*8:w*8+8];out=[];ep=dict(last=None);obs=[];pv=None
 if len(ks)<8:return out
 for i,k in enumerate(ks):
  P,R=pose(T[s,k][o])
  if ep['last'] is None:ep['click']=project(np.array([0,0,.35*HT[o]]),P,R,0)[0][0]
  ms,why=pick(ep,masks(s,k,o,sc),P,R);r=dict(ok=False,reason=why)
  if ms and ep['last'] and any(est.clipped(x) for x in ms):r['reason']='cropped';ms=None
  if ms:
   try:
    a0=est.axis(ms,P,R);r=a0
    if a0['ok']:
     ob=(P,R,[est.outline(x) for x in ms]);r,pv2=est2.solve(obs+[ob],ep['last'] or a0,pv,0.)
     if plaus(r,P,R):pv=pv2;obs.append(ob)
     else:r=dict(ok=False,reason='implausible')
   except (np.linalg.LinAlgError,ValueError,FloatingPointError,IndexError) as x:r=dict(ok=False,reason='solver '+str(x)[:40])
  if r['ok']:
   ep['last']=r;X=np.r_[r['g'][:2],(r['zb']+r['zt'])/2];ep['off']=[(lambda x,y,w,h:np.array([x+w/2,y+h/2]))(*est.bb(q))-project(X,P,R,j)[0][0] for j,q in enumerate(ms)]
  G=ref(s,k,o);l=ep['last'];out.append(dict(s=s,o=o,w=w,i=i,k=k,src=sc,used=len(obs),ok=l is not None,fresh=r['ok'],reason=r.get('reason',''),iou=[iou(x,y) for x,y in zip(ms,G)] if ms else None,**(err(l,o,P,R) if l else {})))
 return out
if __name__=='__main__':
 lim=int(sys.argv[2]) if len(sys.argv)>2 else 150
 J=[(s,k) for k in range(lim) for s in S] if sys.argv[1]=='single' else [(s,o,w,sc) for w in range(min(lim,18)) for s in S for o in O for sc in('g35','ref')]
 with ProcessPoolExecutor(20) as x:L=[r for l in x.map(single if sys.argv[1]=='single' else seq,J,chunksize=1) for r in l]
 json.dump(L,open(f'g/{sys.argv[1]}{"" if lim==150 else lim}.json','w'));print(len(L))

"""python fsgeo.py fill | score"""
import sys,os;os.makedirs('fs',exist_ok=True)
from geo import *
def sel(s,k,o):
 P,R=pose(T[s,k][o]);return pick(dict(last=None,click=project(np.array([0,0,.35*HT[o]]),P,R,0)[0][0]),masks(s,k,o,'g35'),P,R)
def fill(a):
 s,k=a;z=np.zeros((2,H,W),bool)
 for o in O:
  ms,_=sel(s,k,o)
  if ms:z[0]|=ms[0];z[1]|=ms[1]
 np.savez_compressed(f'fs/{s}_{k:03}_fill.npz',m=np.packbits(z,axis=-1))
def score(a):
 s,k=a;out=[]
 for o in O:
  q=T[s,k][o];P,R=pose(q);ms,why=sel(s,k,o);G=ref(s,k,o)
  for g in(0,1):
   r=dict(ok=False,reason=why)
   if ms:
    try:r=est.fs(ms,np.load(f'fs/{s}_{k:03}_{g}.npy').astype(float),P,R,est.axis(ms,P,R))
    except (ValueError,IndexError,FloatingPointError) as x:r=dict(ok=False,reason='solver')
    if r['ok'] and not plaus(r,P,R):r=dict(ok=False,reason='implausible')
   out.append(dict(s=s,k=k,o=o,vis=bool(q['L']['vis'] and q['R']['vis']),src='g35',m=('fsraw','fsgray')[g],ok=r['ok'],reason=r.get('reason',''),iou=[iou(x,y) for x,y in zip(ms,G)] if ms else None,**(err(r,o,P,R) if r['ok'] else {})))
 return out
if __name__=='__main__':
 J=[(s,k) for s in S for k in range(0,150,5)]
 with ProcessPoolExecutor(20) as x:L=list(x.map(dict(fill=fill,score=score)[sys.argv[1]],J))
 if sys.argv[1]=='score':json.dump([r for l in L for r in l],open('g/fs.json','w'))

"""After the runs, on an idle CPU: (1) solver time per method, (2) CAD library without the true model, both on recorded formal trajectories."""
import json,sys,time,numpy as np,cv2,est
from concurrent.futures import ProcessPoolExecutor
from cam import *
K_=np.array([[F,0,C[0]],[0,F,C[1]],[0,0,1.]])
def masks(r,f):
 o=f['img'];ms=[]
 for e in 'LR':
  z=np.load(o+e+'sam.npz');m=np.unpackbits(z['m'],axis=-1).astype(bool);t=cv2.imread(o+e+'gt.png',0)==1;ms.append(m[np.argmax([(q&t).sum()/(q|t).sum() for q in m])])
 return ms
def run(job):
 r,meth,miss=job;s=r['s'];_,h,d=est.CAD[s['target']];g=np.r_[s['xy'][0],772.9606+.35*h];obs=[];last=p=st=None;tm=[];err=[]
 for f in r['track']:
  P=np.array(f['P']);R=rot(f['pry']);ms=masks(r,f)
  if meth in('m4','m5'):
   import cv011
   im=[cv2.imread(f['img']+e+'.png')[:,:,::-1].copy() for e in 'LR'];t=time.perf_counter();q,st=cv011.estimate(*im,K_,B,P,R,st,*ms,mode=meth.upper());tm.append(time.perf_counter()-t)
   continue
  if last and any(map(est.clipped,ms)):continue
  t=time.perf_counter();a=est.axis(ms,P,R);e=a
  if meth!='axis':
   ob=(P,R,[est.outline(x,est.MCAD if meth.startswith('cad') else None) for x in ms]);obs.append(ob)
   if meth=='nocad':e,p=est.nocad(obs,a,ms,P,R,p)
   else:
    only=None
    if miss:hh=a['zt']-a['zb'];only=sorted((n for n in est.CAD if n!=s['target']),key=lambda n:abs(np.log(max(hh,5)/est.CAD[n][1])))[:3]
    e=est.cad([ob] if meth=='cad' else obs,last or a,only)
  tm.append(time.perf_counter()-t);last=e;err=np.array(e['g'])-g
 out=dict(scene=r['scene'],object=s['target'],method=meth,ms=[x*1e3 for x in tm])
 if miss:
  al=err@look(np.r_[(g-P)[:2],0])[:,2];lat=err@look(np.r_[(g-P)[:2],0])[:,0];out.update(model=last['name'],err=float(np.linalg.norm(err)),lat=float(lat),along=float(al),height=float(err[2]),dd=last['diam']-d,ok=bool(abs(lat)+d/2<=40 and abs(al)<=10 and abs(err[2])<=10))
 return out
if __name__=='__main__':
 A=json.load(open('main/result.json'));res={'time':{},'miss':[]}
 for m in 'axis cad cadfuse nocad m4 m5'.split():
  v=[x for r in A if r['method']==m and int(r['scene'][3:])%6<1 or r['method']==m and int(r['scene'][3:]) in(1,2,3) for x in run((r,m,False))['ms'][1:]]
  res['time'][m]=[float(np.median(v)),float(np.percentile(v,95)),len(v)];print(m,res['time'][m],flush=True)
 with ProcessPoolExecutor(8) as ex:res['miss']=list(ex.map(run,[(r,'cadfuse',True) for r in A if r['method']=='cadfuse']))
 q=res['miss'];print('miss',np.median([x['err'] for x in q]),max(x['err'] for x in q),sum(x['ok'] for x in q));[print(x['object'],x['model'],round(x['err'],1),round(x['along'],1),round(x['height'],1),round(x['dd'],1),x['ok']) for x in q]
 json.dump(res,open('extra.json','w'))

"""Closed loop. python loop.py SPLIT N SEED OUT METHODS [--noise]. Truth is used only for: rendering, frame-0 click, scoring."""
import sys,json,os,time,subprocess,importlib.util
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from cam import *;from scenes import make;import est
split,n,base,out,methods=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5].split(',');noise='--noise' in sys.argv
STOP=250.;STEP=50.;TURN=12.;MAXF=20;PITCH=-15.
os.makedirs(out,exist_ok=True);S='../stereo/'
class Srv:
 def __init__(s,py,f):s.p=subprocess.Popen([S+py,f],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(out+'/'+f+'.err','w'),text=True);assert s.p.stdout.readline().strip()=='ready',f
 def __call__(s,**q):s.p.stdin.write(json.dumps(q)+'\n');s.p.stdin.flush();return json.loads(s.p.stdout.readline())
NR=3
rs=[Srv('.lab/venv/bin/python','render_server.py') for _ in range(NR)];sam=Srv('.seg/venv/bin/python','sam_server.py');fsr=Srv('.fs/venv/bin/python','fs_server.py') if 'fs' in methods or 'fsgray' in methods else None
truth={o:(v[1],v[2]) for o,v in est.CAD.items()}
def gt(s):h,d=truth[s['target']];x,y=s['xy'][0];z=772.7606+.2;return np.array([x,y,z+.35*h]),d,z,h
def load(p):
 z=np.load(p+'sam.npz');return np.unpackbits(z['m'],axis=-1)[:,:H,:W].astype(bool) if len(z['m']) else np.zeros((0,H,W),bool)
def pick(ep,ms,P,R):
 """left: click (frame 0) or projected previous estimate; right: epipolar match + projected estimate."""
 L,Rr=ms
 if not len(L) or not len(Rr):return None,'no_mask'
 b=lambda m:np.array([(lambda x,y,w,h:[x+w/2,y+h/2,w,h])(*est.bb(q)) for q in m],float)
 bl,br=b(L),b(Rr)
 if ep['last'] is None:
  u=np.array(ep['click']);inside=[m[int(round(u[1])),int(round(u[0]))] for m in L];d=np.linalg.norm(bl[:,:2]-u,axis=1)-1e4*np.array(inside);i=int(d.argmin())
  if not inside[i] and d[i]>60:return None,'click_missed'
  exp=None
 else:
  c=ep['last'];X=np.r_[c['g'][:2],(c['zb']+c['zt'])/2]
  uv,_=project(X,P,R,0);d=np.linalg.norm(bl[:,:2]-uv[0],axis=1);i=int(d.argmin())
  ul=np.r_[project(np.r_[c['g'][:2],c['zb']],P,R,0)[0][0],project(np.r_[c['g'][:2],c['zt']],P,R,0)[0][0]]
  if d[i]>max(60,.6*bl[i,3]):return None,'track_lost'
  exp=project(X,P,R,1)[0][0]
 q=br-bl[i];cost=abs(q[:,1])+.6*np.hypot(q[:,2],q[:,3])+np.where(q[:,0]<-2,0,1000)
 if exp is not None:cost=cost+.3*np.linalg.norm(br[:,:2]-exp,axis=1)
 j=int(cost.argmin())
 if cost[j]>120:return None,'no_pair'
 return (L[i],Rr[j]),''
mod=None
if any(m in('m4','m5') for m in methods):
 import cv011 as mod
Kmat=np.array([[F,0,C[0]],[0,F,C[1]],[0,0,1.]])
def estimate(ep,ms,o,P,R,disp):
 m=ep['method']
 if m in('m4','m5'):
  import cv2
  im=[cv2.imread(o+e+'.png')[:,:,::-1].copy() for e in 'LR']
  r,ep['state']=mod.estimate(im[0],im[1],Kmat,B,P,R,ep.get('state'),ms[0],ms[1],mode=m.upper())
  if not r['ok']:return dict(ok=False,reason=str(r.get('reason')))
  return dict(ok=True,g=list(map(float,r['grasp_world_mm'])),zb=float(r['z_bottom_mm']),zt=float(r['z_top_mm']),diam=None if r.get('diam_mm') is None else float(r['diam_mm']))
 if ep['last'] and any(est.clipped(x) for x in ms):return dict(ok=False,reason='cropped')   # height is unobservable: keep last uncropped estimate
 a=est.axis(ms,P,R)
 if m=='axis' or not a['ok']:return a
 if m in('fs','fsgray'):return est.fs(ms,disp,P,R,a)
 ob=(P,R,[est.outline(x,est.MCAD if m.startswith('cad') else None) for x in ms])
 # a severely cropped frame has too few real contour directions to start from: seed from history
 seed=a if not any(est.clipped(x) for x in ms) or ep['last'] is None else ep['last']
 known=[ep['last']['name']] if ep['last'] and any(est.clipped(x) for x in ms) else None   # identity is only chosen on uncropped views
 if m=='cad':return est.cad([ob],seed,known)
 ep['obs'].append(ob)
 if m.startswith('cadfuse'):return est.cad(ep['obs'],ep['last'] or seed,known)
 r,ep['p']=est.nocad(ep['obs'],seed,ms,P,R,ep.get('p'));return r
def turn(R,R2,lim):
 from scipy.spatial.transform import Rotation as Q
 v=Q.from_matrix(R2@R.T).as_rotvec();a=np.degrees(np.linalg.norm(v));return R2 if a<=lim else Q.from_rotvec(v*lim/a).as_matrix()@R
def control(ep,e):
 """next pose from own estimate only. Slide onto the grasp line, keep the vessel centred, stop looking at 250 mm."""
 g=np.array(e['g']);P=ep['P'];h=g[:2]-P[:2] if ep['az'] is None else None
 if ep['az'] is None:ep['az0']=ep['az']=np.arctan2(h[1],h[0])
 az=ep['az0']
 dist=np.linalg.norm(g-P)
 if ep['method'].endswith('arc'):   # sweep sideways on the way in, for extra parallax
  az=ep['az0']-np.sign(np.sin(ep['az0']-np.pi/2)+1e-9)*np.radians(35)*np.clip((750-dist)/500,0,1)
 a=np.array([np.cos(np.radians(PITCH))*np.cos(az),np.cos(np.radians(PITCH))*np.sin(az),np.sin(np.radians(PITCH))])
 s=max(STOP,dist-STEP);d=g-s*a-P;l=np.linalg.norm(d)
 if l>1.3*STEP:d*=1.3*STEP/l
 P2=P+d;mid=np.r_[g[:2],(e['zb']+e['zt'])/2]
 return P2,turn(ep['R'],look(mid-P2,0),TURN),a,bool(dist<=STOP+3)
def score(ep,e,g,d,z,h):
 k=np.array(e['g'])-g;R=look(ep['a']);r=d/2
 lat,down,al=k@R[:,0],k@R[:,1],k@R[:,2]
 zf=(e['g'][2]-z)/h
 return dict(err=float(np.linalg.norm(k)),lat=float(lat),height=float(k[2]),along=float(al),diam=e['diam'],diam_true=float(d))
def run_all():
 eps=[]
 for s in make(split,n,base):
  g,d,z,h=gt(s)
  for m in methods:
   P=np.array(s['P']);R=rot(s['pry']);rng=np.random.default_rng(s['seed']+99)
   eps.append(dict(s=s,method=m,P=P,R=R,click=project(g,P,R,0)[0][0].tolist(),last=None,obs=[],az=None,done=False,frames=[],rng=rng,hand=(rng.normal(0,1/np.sqrt(3),3),rng.normal(0,.2/np.sqrt(3),3)) if noise else None))
 from scipy.spatial.transform import Rotation as Q
 import queue,threading
 rq=queue.Queue();[rq.put(r) for r in rs];sl=threading.Lock();fl=threading.Lock();first={};gl=threading.Lock()
 def shoot(e,k):
  Pt,Rt=e['P'],e['R']
  # what the camera really does vs what the robot believes (noise mode: fixed hand-eye offset 1 mm/0.2 deg + per-pose 0.5 mm/0.1 deg)
  if noise:
   a=e['rng'].normal(0,.5/np.sqrt(3),3);b=e['rng'].normal(0,.1/np.sqrt(3),3);Pt=Pt+Rt@e['hand'][0]+a;Rt=Rt@Q.from_rotvec(np.radians(e['hand'][1]+b)).as_matrix()
  shared=k==0 and not noise
  o=e['out']=f"{out}/{e['s']['id']}"+('_0' if shared else f"_{e['method']}_{k}");e['Pt']=Pt
  def go():
   r=rq.get()
   try:t=dict(render=r(scene=e['s'],P=Pt.tolist(),pry=pry(Rt).tolist(),seed=e['s']['seed']+k*1000,out=o,spp=16)['sec'])
   finally:rq.put(r)
   with sl:t['sam']=sam(out=o)['sec']
   return t
  if shared:
   with gl:l=first.setdefault(o,[threading.Lock(),None])
   with l[0]:
    if l[1] is None:l[1]=go()
    t=dict(l[1])
  else:t=go()
  if e['method'] in('fs','fsgray'):
   if e['method']=='fsgray':
    ms,_=pick(e,(load(o+'L'),load(o+'R')),e['P'],e['R'])
    if ms:np.savez_compressed(o+'grey.npz',m=np.packbits(np.array(ms),axis=-1))
   with fl:t[e['method']]=fsr(out=o,grey=e['method']=='fsgray')['sec']
  return {o:t}

 def step(e,k,tm):
  s=e['s'];o=e['out'];P,R=e['P'],e['R'];g,d,z,h=gt(s)
  ms,why=pick(e,(load(o+'L'),load(o+'R')),P,R);t=time.perf_counter()
  try:r=estimate(e,ms,o,P,R,np.load(o+e['method']+'.npy').astype(float) if e['method'] in('fs','fsgray') else None) if ms else dict(ok=False,reason=why)
  except (np.linalg.LinAlgError,ValueError,FloatingPointError) as x:r=dict(ok=False,reason='solver '+str(x)[:60])
  if r['ok'] and (not np.isfinite(r['g']).all() or np.linalg.norm(np.array(r['g'])-P)>2000 or (np.array(r['g'])-P)@R[:,2]<50):r=dict(ok=False,reason='implausible')
  dt=time.perf_counter()-t
  f=dict(k=k,img=o,P=P.tolist(),pry=pry(R).tolist(),Pcam=e['Pt'].tolist(),est=r,ms=dict(render=tm[o]['render']*1e3,sam=tm[o]['sam']*1e3,fs=tm[o].get(e['method'],0)*1e3,solve=dt*1e3),dist=float(np.linalg.norm(g-P)))
  if ms:
   from PIL import Image
   f['iou']=[float((m&t).sum()/(m|t).sum()) for m,t in zip(ms,[np.array(Image.open(o+q+'gt.png'))==1 for q in 'LR'])];f['clip']=[bool(est.clipped(m)) for m in ms]
  if r['ok']:f['err']=float(np.linalg.norm(np.array(r['g'])-g))
  e['frames'].append(f)
  if not r['ok']:
   e['miss']=e.get('miss',0)+(r['reason']!='cropped')
   if e['last'] is None or e['miss']>2:e['done']=True;e['end']=r['reason'];return
   r=e['last'];f['hold']=True      # keep going on the last estimate for at most two frames
  else:e['miss']=0;e['last']=r
  P2,R2,a,stop=control(e,r)
  if stop:e['done']=True;e['end']='grasp';e['a']=a;return
  e['P'],e['R']=P2,R2

 def trajectory(e):
  for k in range(MAXF):
   step(e,k,shoot(e,k))
   if e['done']:break
  print(e['s']['id'],e['method'],e.get('end','timeout'),len(e['frames']),flush=True)
 with ThreadPoolExecutor(14) as t:list(t.map(trajectory,eps))
 rows=[]
 for e in eps:
  g,d,z,h=gt(e['s']);r=dict(scene=e['s']['id'],target=e['s']['target'],method=e['method'],end=e.get('end','timeout'),frames=len(e['frames']))
  if r['end']=='grasp':
   l=e['last'];p=score(e,l,g,d,z,h);r.update(p);r['final']=l;r['a']=e['a'].tolist()
   if noise:   # tool follows the believed pose; only repeatability is added
    R=look(e['a']);t=np.array(l['g'])+e['rng'].normal(0,.5/np.sqrt(3),3);l2=dict(l,g=t.tolist());r.update(score(e,l2,g,d,z,h))
  r['track']=e['frames'];r['s']=e['s'];rows.append(r)
 json.dump(rows,open(out+'/result.json','w'))
 for m in methods:
  q=[r for r in rows if r['method']==m];x=np.array([r['err'] for r in q if r['end']=='grasp'])
  0 and print(m,'arrive',len(x),'/',len(q),'median %.2f max %.2f'%(np.median(x),x.max()) if len(x) else '',[(r['scene'],r['end'],r['frames'],round(r.get('err',-1),1),[round(r.get(c,0),1) for c in('lat','along','height')],r.get('diam') and round(r['diam']-r['diam_true'],1),(r.get('final') or {}).get('name','')) for r in q],flush=True)
run_all()
os._exit(0)

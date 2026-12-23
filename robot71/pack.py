"""Summaries, CSVs and replay images. python pack.py MAIN NOISE OUT"""
import json,sys,csv,io,base64,cv2,numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from cam import *;import est
NAMES=dict(axis='掩码中轴',fsgray='填灰 + FoundationStereo',cad='CAD 轮廓 · 单帧',cadfuse='CAD 轮廓 · 多帧',nocad='无 CAD 轮廓 · 多帧',m4='CV-011 M4 · 单帧',m5='CV-011 M5 · 多帧')
OBJ=dict(beaker2='小烧杯',conical_bottle01='小锥形瓶',conical_bottle02='中锥形瓶',graduated_cylinder_03='量筒')
A=json.load(open(sys.argv[1]+'/result.json'));Z=json.load(open(sys.argv[2]+'/result.json')) if sys.argv[2]!='-' else []
def ok(r):return r['end']=='grasp' and abs(r['lat'])+r['diam_true']/2<=40 and abs(r['along'])<=10 and abs(r['height'])<=10
def rd(x,n=3):return '' if x is None else round(float(x),n)
def rowsof(a,cond):
 o=[]
 for r in a:
  u=[f for f in r['track'] if 'err' in f];f=r.get('final') or {}
  o.append(dict(condition=cond,scene=r['scene'],object=r['target'],method=r['method'],end=r['end'],looks=len(r['track']),used=len(u),cropped=sum(f['est'].get('reason')=='cropped' for f in r['track']),
   start_mm=rd(r['track'][0]['dist'],1),first_error_mm=rd(u[0]['err'] if u else None),error_mm=rd(r.get('err')),jaw_mm=rd(r.get('lat')),approach_mm=rd(r.get('along')),height_mm=rd(r.get('height')),
   diameter_mm=rd(r.get('diam')),true_diameter_mm=rd(r.get('diam_true')),jaw_clearance_mm=rd(40-r['diam_true']/2-abs(r['lat'])) if 'lat' in r else '',grasp=int(ok(r)),model=f.get('name',''),
   min_iou=rd(min([min(f['iou']) for f in r['track'] if 'iou' in f] or [0]),4)))
 return o
def table(rows):
 out=[]
 for m in NAMES:
  q=[r for r in rows if r['method']==m]
  if not q:continue
  e=np.array([r['error_mm'] for r in q if r['error_mm']!='']);n=len(q);c=lambda k:float(np.median([abs(r[k]) for r in q if r[k]!='']))
  out.append(dict(method=m,name=NAMES[m],n=n,arrive=len(e),grasp=sum(r['grasp'] for r in q),median=float(np.median(e)),mean=float(e.mean()),p95=float(np.percentile(e,95)),max=float(e.max()),lt1=int((e<1).sum()),lt3=int((e<3).sum()),lt5=int((e<5).sum()),jaw=c('jaw_mm'),approach=c('approach_mm'),height=c('height_mm'),first=float(np.median([r['first_error_mm'] for r in q if r['first_error_mm']!=''])),
   objects={o:[sum(r['grasp'] for r in q if r['object']==o),sum(r['object']==o for r in q),float(np.median([r['error_mm'] for r in q if r['object']==o and r['error_mm']!=''] or [np.nan]))] for o in OBJ}))
 return out
def text(a):
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=a[0],lineterminator='\n');w.writeheader();w.writerows(a);return f.getvalue()
rows=rowsof(A,'exact')+rowsof(Z,'calibration_error')
steps=[]
for cond,a in (('exact',A),('calibration_error',Z)):
 for r in a:
  for f in r['track']:
   g=f['est'].get('g') or [None]*3
   steps.append(dict(condition=cond,scene=r['scene'],method=r['method'],step=f['k'],x=rd(f['P'][0]),y=rd(f['P'][1]),z=rd(f['P'][2]),pitch=rd(f['pry'][0]),roll=rd(f['pry'][1]),yaw=rd(f['pry'][2]),true_distance=rd(f['dist']),est_x=rd(g[0]),est_y=rd(g[1]),est_z=rd(g[2]),error_mm=rd(f.get('err')),used=int(f['est']['ok']),reason=f['est'].get('reason',''),iou_left=rd(f['iou'][0],4) if 'iou' in f else '',iou_right=rd(f['iou'][1],4) if 'iou' in f else '',render_ms=rd(f['ms']['render'],1),sam_ms=rd(f['ms']['sam'],1),fs_ms=rd(f['ms']['fs'],1),solve_ms_shared_cpu=rd(f['ms']['solve'],1)))
curve={}
for m in NAMES:
 b=defaultdict(list)
 for r in A:
  if r['method']==m:
   for f in r['track']:
    if 'err' in f:b[int(round(f['dist']/50))*50].append(f['err'])
 curve[m]=[[d,float(np.median(v)),len(v)] for d,v in sorted(b.items(),reverse=True) if len(v)>=6]
def shot(job):
 r,f=job;o=f['img'];im=cv2.imread(o+'L.png');P=np.array(f['P']);R=rot(f['pry']);z=np.load(o+'Lsam.npz');e=f['est']
 if e.get('ok'):
  g=np.array(e['g']);uv,_=project(g,P,R,0)
  ms=np.unpackbits(z['m'],axis=-1).astype(bool);c=project([g[0],g[1],(e['zb']+e['zt'])/2],P,R,0)[0][0]
  if len(ms):
   j=min(range(len(ms)),key=lambda j:np.hypot(*(np.array([est.bb(ms[j])[0]+est.bb(ms[j])[2]/2,est.bb(ms[j])[1]+est.bb(ms[j])[3]/2])-c)))
   cs,_=cv2.findContours(ms[j].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(im,cs,-1,(60,200,255),3)
  cv2.drawMarker(im,tuple(np.rint(uv[0]).astype(int).tolist()),(255,60,220),cv2.MARKER_CROSS,46,5)
 return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',cv2.resize(im,(400,240),interpolation=cv2.INTER_AREA),[1,62])[1]).decode()
scenes=sorted({r['scene'] for r in A});keep=scenes[:4]
with ThreadPoolExecutor(16) as ex:
 rep=[]
 for r in A:
  g,h=None,None;t=dict(scene=r['scene'],method=r['method'],object=r['target'],end=r['end'],err=r.get('err'),grasp=int(ok(r)),lat=r.get('lat'),along=r.get('along'),height=r.get('height'))
  ht=est.CAD[r['target']][1];t['g']=[*r['s']['xy'][0],772.9606+.35*ht];t['others']=r['s']['xy'][1:]
  t['f']=[dict(P=[round(v,1) for v in f['P']],a=[round(v,1) for v in f['pry']],d=round(f['dist'],1),e=round(f['err'],2) if 'err' in f else None,w=f['est'].get('reason',''),g=[round(v,2) for v in f['est']['g']] if f['est'].get('ok') else None) for f in r['track']]
  if r['scene'] in keep:
   for q,im in zip(t['f'],ex.map(shot,[(r,f) for f in r['track']])):q['im']=im
  rep.append(t)
T=table(rows[:len(A)]);Tn=table(rows[len(A):]) if Z else []
json.dump(dict(table=T,noise=Tn,curve=curve,names=NAMES,objects=OBJ,replay=rep,csv=text(rows),steps=text(steps)),open(sys.argv[3],'w'),ensure_ascii=False,separators=(',',':'))
for t in T+Tn:print({k:(round(v,2) if isinstance(v,float) else v) for k,v in t.items() if k!='objects'},{k:[v[0],v[1],round(v[2],2)] for k,v in t['objects'].items()})

"""adds real.json['track']: old vs new association (dev / held-out / sim) + side-by-side examples"""
import csv,io,base64,re
from track import *
from stats import g3,Z
H0=json.load(open('g/track_hold.json'));DV='g/track_dev.json'
if not os.path.exists(DV):json.dump(go(['checkered','plain'],[0]),open(DV,'w'))
D=json.load(open(DV));SM=json.load(open('g/track_sim.json'));SC=dict(checkered='格子桌布',flowered='花桌布',plain='白桌布',without='深色木桌')
def st(L):
 e=np.array([v[-1]['e'] if v[-1]['ok'] else np.inf for v in L]);c=[r for v in L for r in v]
 return dict(n=len(L),med=float(np.median(e)),p90=float(np.percentile(e,90)),le5=int((e<=5).sum()),big=int((e>50).sum()),wrong=sum(bool(r['iou']) and min(r['iou'])<.3 for r in c),frames=len(c),skip=sum(not r['fresh'] for r in c))
tab=[]
for n,L in(('调试：格子、白桌布',D),('验证：花桌布、深色木桌',[v for v in H0 if v[0]['mode']==0]),('验证照片打乱顺序',[v for v in H0 if v[0]['mode']==1])):
 tab.append(dict(name=n,old=st([v for v in L if v[0]['m']=='old']),new=st([v for v in L if v[0]['m']=='new'])))
CN=dict(normal='普通',unseen='没见过的容器',occluded='遮挡',tilted='倾斜');sim=[]
for c,n in CN.items():
 row=dict(name=n)
 for m in('old','new'):
  q=[r for r in SM if r['cond']==c and r['m']==m];e=np.array([r['err'] if r['err'] is not None else np.inf for r in q]);F=[f for r in q for f in r['f']];row[m]=dict(n=len(q),med=float(np.median(e)),p90=float(np.percentile(e,90)),le5=int((e<=5).sum()),wrong=sum(f.get('iou',1)<.3 for f in F),frames=len(F))
 sim.append(row)
key=lambda v:(v[0]['s'],v[0]['o'],v[0]['mode'],v[0]['w']);O1={key(v):v for v in H0 if v[0]['m']=='old'};N1={key(v):v for v in H0 if v[0]['m']=='new'};er=lambda v:v[-1]['e'] if v[-1]['ok'] else 9e9
b=sum(er(O1[k])>50>=er(N1[k]) for k in O1);w=sum(er(N1[k])>50>=er(O1[k]) for k in O1);gain=[er(N1[k])-er(O1[k]) for k in O1];print('rescued',b,'broken',w,'better by>1mm',sum(x<-1 for x in gain),'worse by>1mm',sum(x>1 for x in gain),'of',len(gain))
bad=[k for k in N1 if er(N1[k])>50];print('left',[(k,[round(min(r['iou']),2) if r['iou'] else r['reason'] for r in N1[k]],round(er(N1[k]))) for k in bad])
print('pick ms old/new',[np.median([r['pick_ms'] for v in d.values() for r in v]).round(1) for d in(O1,N1)])
def fig(v):
 F=[]
 for r in v:
  s,o,k=r['s'],r['o'],r['k'];P,R=pose(T[s,k][o]);G=ref(s,k,o)[0];im=np.uint8(np.clip(cv2.imread(f'ttd/D/{s}_tablecloth/images/left_camera/img_{k:06}.png').astype(float)*1.25,0,255))
  if r['iou']:
   ms=unp(np.load(f'sam/{s}_{k:03}L.npz'),'g',.35);t=r['iou'][0];m=min(ms,key=lambda x:abs(iou(x,G)-t)) if t>.001 else None
   if m is not None:cv2.drawContours(im,cv2.findContours(m.astype('uint8'),0,1)[0],-1,(60,200,255),2)
  y,x=np.where(G);c=np.array([x.mean(),y.mean()]);h=max(np.ptp(x),np.ptp(y),110)*1.25;M2=np.float32([[180/h,0,180-c[0]*180/h],[0,180/h,180-c[1]*180/h]]);z=cv2.warpAffine(im,M2,(360,360),flags=cv2.INTER_CUBIC);g=np.array([0,0,.35*HT[o]])
  for p,col in((g,(90,220,60)),(g3(r,s,k,o)+g if r['ok'] else None,(255,60,220))):
   if p is None:continue
   u=project(p,P,R,0)[0][0]@M2[:,:2].T+M2[:,2]
   if abs(u).max()<4000:cv2.drawMarker(z,tuple(int(round(t)) for t in u),col,cv2.MARKER_CROSS,26,3)
  F.append(dict(e=round(r['e'],1) if r['ok'] else None,w=r['reason'],i=round(min(r['iou']),2) if r['iou'] else None,im='data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',z,[1,70])[1]).decode()))
 return F
res=sorted([k for k in O1 if er(O1[k])>50>=er(N1[k])],key=lambda k:er(N1[k])-er(O1[k]))[:4];ex=[(k,'救回') for k in res]+[(k,'仍失败') for k in sorted(bad,key=lambda k:-er(N1[k]))[:2]]+[(k,'变差') for k in sorted([k for k in O1 if k not in bad],key=lambda k:er(O1[k])-er(N1[k]))[:1]]
rows=[dict(set=n,scene=r['s'],object=r['o'],order=r['mode'],group=r['w'],step=r['i']+1,frame=r['k'],method=r['m'],frames_used=r['used'],error_mm=round(r['e'],2) if r['ok'] else '',iou_min=round(min(r['iou']),4) if r['iou'] else '',skipped=r['reason']) for n,L in(('dev',D),('heldout',H0)) for v in L for r in v]
o=io.StringIO();wr=csv.DictWriter(o,rows[0].keys());wr.writeheader();wr.writerows(rows)
X=json.load(open('real.json'));X['track']=dict(table=tab,sim=sim,csv=o.getvalue(),ex=[dict(name=f'{t} · {Z[k[1]]} · {SC[k[0]]}'+(' · 打乱顺序' if k[2] else ''),old=fig(O1[k]),new=fig(N1[k])) for k,t in ex]);json.dump(X,open('real.json','w'),ensure_ascii=False,separators=(',',':'),allow_nan=False)
for r in tab:print(r)
print(os.path.getsize('real.json')/1e6,[ (e['name'],[f['e'] for f in e['old']],[f['e'] for f in e['new']]) for e in X['track']['ex']])

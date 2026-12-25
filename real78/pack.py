"""real.json for CV-014"""
import csv,io,base64
from collections import defaultdict
from geo import *
from stats import S1,SQ,FS,Z,q
ST=json.load(open('g/stats.json'));M=json.load(open('g/mask.json'));SC=dict(checkered='格子桌布',flowered='花桌布',plain='白桌布',without='深色木桌')
rd=lambda v,n=2:'' if v is None else round(v,n)
def text(R):
 o=io.StringIO();w=csv.DictWriter(o,R[0].keys());w.writeheader();w.writerows(R);return o.getvalue()
mk={}
for by,vs in(('o',O),('s',S)):
 for v in vs+[None]:
  A=np.array([r['iou'] for r in M if r['src']=='g35' and r['vis'] and v in(None,r[by])]);mk[v or 'all']=dict(n=len(A),med=float(np.median(A)),mean=float(A.mean()),half=int((A>=.5).sum()),nine=int((A>=.9).sum()))
b60=sum(r['iou']>=.5 for r in M if r['src']=='b60' and r['vis'])
one=[dict(scene=r['s'],frame=r['k'],object=r['o'],visible=int(r['vis']),mask=dict(g35='sam3_glass_0.35',ref='reference')[r['src']],method=r['m'],distance_mm=rd(r['dist'],1),iou_left=rd(r['iou'][0],4) if r['iou'] else '',iou_right=rd(r['iou'][1],4) if r['iou'] else '',error_mm=rd(r.get('e')),forward_mm=rd(r.get('along')),side_mm=rd(r.get('lat')),height_mm=rd(r.get('height')),reason=r['reason']) for r in S1 if r['src']!='b60']
one+=[dict(scene=r['s'],frame=r['k'],object=r['o'],visible=int(r['vis']),mask='sam3_glass_0.35',method=r['m'],distance_mm='',iou_left=rd(r['iou'][0],4) if r['iou'] else '',iou_right=rd(r['iou'][1],4) if r['iou'] else '',error_mm=rd(r.get('e')),forward_mm=rd(r.get('along')),side_mm=rd(r.get('lat')),height_mm=rd(r.get('height')),reason=r['reason']) for r in FS]
sq=[dict(scene=r['s'],object=r['o'],window=r['w'],step=r['i']+1,frame=r['k'],mask=dict(g35='sam3_glass_0.35',ref='reference')[r['src']],frames_used=r['used'],error_mm=rd(r.get('e')),hypothesis=r.get('hyp',''),skipped=r['reason'],iou_min=rd(min(r['iou']),4) if r['iou'] else '') for r in SQ]
mc=[dict(scene=r['s'],frame=r['k'],eye=r['eye'],object=r['o'],visible=int(r['vis']),prompt=dict(g35='glass>=0.35',b60='glass beaker>=0.60')[r['src']],best_iou=rd(r['iou'],4),regions=r['n'],unmatched_regions=r['extra']) for r in M]
SEC=json.load(open('g/sector.json'))
sect={o or 'all':q([r for r in SEC if r['i']==7 and o in(None,r['o'])]) for o in[None]+O}
scsv=[dict(scene=r['s'],object=r['o'],group=r['w'],step=r['i']+1,frame=r['k'],span_deg=rd(r['span'],1),frames_used=r['used'],error_mm=rd(r.get('e')),hypothesis=r.get('hyp',''),skipped=r['reason']) for r in SEC]
WN=defaultdict(list)
for r in SQ:
 if r['src']=='g35':WN[r['s'],r['o'],r['w']].append(r)
# replay: for each object the windows at the 10/50/90 % rank of final error, plus the worst
pickw=[]
for o in O:
 L=sorted([k for k in WN if k[1]==o],key=lambda k:WN[k][-1]['e'])
 for f,n in((.1,'较好'),(.5,'中等'),(.9,'较差'),(1,'最差')):pickw.append((L[min(len(L)-1,int(f*len(L)))],n))
def replay(a):
 (s,o,w),n=a;F=[]
 ep=dict(last=None)
 from stats import g3
 for r in WN[s,o,w]:
  k=r['k'];P,R=pose(T[s,k][o]);G=ref(s,k,o)[0];im=cv2.imread(f'ttd/D/{s}_tablecloth/images/left_camera/img_{k:06}.png').astype(float);im=np.uint8(np.clip(im*1.25,0,255))
  ms=unp(np.load(f'sam/{s}_{k:03}L.npz'),'g',.35);X=g3(r,s,k,o)+np.array([0,0,.35*HT[o]]) if r['ok'] else None
  y,x=np.where(G);c=np.array([x.mean(),y.mean()]);h=max(np.ptp(x),np.ptp(y),110)*.8
  for m in ms:cv2.drawContours(im,cv2.findContours(m.astype('uint8'),0,1)[0],-1,(60,200,255),1)
  cv2.drawContours(im,cv2.findContours(G.astype('uint8'),0,1)[0],-1,(90,220,60),1)
  M2=np.float32([[210/h,0,210-c[0]*210/h],[0,210/h,210-c[1]*210/h]]);z=cv2.warpAffine(im,M2,(420,420),flags=cv2.INTER_CUBIC)
  g=np.array([0,0,.35*HT[o]])
  for p,col in((g,(90,220,60)),(X,(255,60,220))):
   if p is None:continue
   u=project(p,P,R,0)[0][0]@M2[:,:2].T+M2[:,2]
   if abs(u).max()<5000:cv2.drawMarker(z,tuple(int(round(t)) for t in u),col,cv2.MARKER_CROSS,26,3)
  F.append(dict(k=k,e=rd(r.get('e'),1) if r['ok'] else None,u=r['used'],w=r['reason'],i=round(min(r['iou']),2) if r['iou'] else None,im='data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',z,[1,72])[1]).decode()))
 return dict(name=f'{Z[o]} · {n} · {SC[s]}',f=F)
if __name__=='__main__':
 with ProcessPoolExecutor(20) as x:RP=list(x.map(replay,pickw))
 json.dump(dict(names=Z,scenes=SC,mask=mk,beaker=dict(hit=b60,n=sum(r['src']=='b60' and r['vis'] for r in M)),seq=ST['seq'],one=ST['one'],fs=ST['fs'],replay=RP,sector=sect,sectorcsv=text(scsv),csv=text(sq),single=text(one),masks=text(mc),chart='data:image/png;base64,'+base64.b64encode(open('g/chart.png','rb').read()).decode()),open('real.json','w'),ensure_ascii=False,separators=(',',':'),allow_nan=False)
 print(os.path.getsize('real.json')/1e6,len(sq),len(one),len(mc),b60)

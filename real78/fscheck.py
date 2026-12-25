from geo import *
from collections import defaultdict
D=defaultdict(list);yy,xx=np.mgrid[:H,:W]
for s in S:
 for k in range(0,150,5):
  P,R=pose(T[s,k]['glass']);d=[np.load(f'fs/{s}_{k:03}_{g}.npy').astype(float) for g in(0,1)];z=np.unpackbits(np.load(f'fs/{s}_{k:03}_fill.npz')['m'],axis=-1).astype(bool)[0]
  o=P-B/2*R[:,0]
  # table disparity on a ring just outside each vessel (table z=0 in every object frame)
  n=R.T@np.array([0,0,1.]);r=np.stack([(xx-C[0])/F,(yy-C[1])/F,np.ones((H,W))],-1);Z=-o[2]/(r@n);td=F*B/Z
  a=np.any([ref(s,k,q)[0] for q in O],0)
  ring=cv2.dilate(a.astype('uint8'),np.ones((41,41)))>0;ring&=~(cv2.dilate((a|z).astype('uint8'),np.ones((9,9)))>0)
  e=(d[0]-td)[ring];D['table px '+s].append(np.median(e));D['table within1px '+s].append(np.mean(abs(e)<1))
  for q in O:
   if not(T[s,k][q]['L']['vis'] and T[s,k][q]['R']['vis']):continue
   P2,R2=pose(T[s,k][q]);g=np.array([0,0,.35*HT[q]]);uv=project(g,P2,R2,0)[0][0].astype(int);zc=(g-(P2-B/2*R2[:,0]))@R2[:,2];true=F*B/zc
   if 5<uv[0]<W-5 and 5<uv[1]<H-5:
    for i,m in enumerate(('raw','grey')):D[f'{m} {q}: disp minus axis-disp, table there'].append((np.median(d[i][uv[1]-4:uv[1]+5,uv[0]-4:uv[0]+5])-true,td[uv[1],uv[0]]-true))
for k,v in D.items():print(k,np.median(v,0).round(2))

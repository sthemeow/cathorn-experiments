"""Cross-eye check of SAM3 text instances. Drops an instance if the other eye has no same-shape partner after a horizontal shift."""
import json,sys,numpy as np,cv2,time
from pathlib import Path
F,B=500.,.08
def load(p,k,e):
 v=json.load(open(p/'gpu'/f'{k}_{e}.json'))['instances'];return [(cv2.imread(str(p/'gpu'/i['file']),0)>0,i['score'],i['prompt']) for i in v]
def box(m):x,y,w,h=cv2.boundingRect(m.astype('uint8'));return x,y,x+w,y+h
def agree(a,b,sgn):
 """best IoU of a shifted by disparity d (sgn=-1 for left->right), depth 0.25-2 m; band cut by either image edge is ignored."""
 A=box(a);Bb=box(b);H,W=a.shape
 if min(A[3],Bb[3])-max(A[1],Bb[1])<=0:return 0.
 best=0.
 c={round(Bb[i]-A[i]) for i in(0,2)}|{round((Bb[0]+Bb[2]-A[0]-A[2])/2)}
 for s in {q+t for q in c for t in(-3,0,3)}:
  if not F*B/2<=sgn*s<=F*B/.25:continue
  M=np.zeros_like(a);v=np.zeros(W,bool)
  if s>=0:M[:,s:]=a[:,:W-s];v[s:]=1
  else:M[:,:s]=a[:,-s:];v[:s]=1
  bb=b&v;u=np.count_nonzero(M|bb)
  if u:best=max(best,np.count_nonzero(M&bb)/u)
 return best
def scores(L,R):
 a=np.array([[agree(x[0],y[0],-1) for y in R] for x in L]) if L and R else np.zeros((len(L),len(R)))
 return (a.max(1) if len(R) else np.zeros(len(L))),(a.max(0) if len(L) else np.zeros(len(R)))
def union(I,keep):
 m=np.zeros((384,640),bool)
 for (x,_,_),k in zip(I,keep):
  if k:m|=x
 return m
def iou(m,g):return 100*np.count_nonzero(m&g)/max(1,np.count_nonzero(m|g))

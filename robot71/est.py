"""Estimators. Inputs: two masks (+disparity for FS), own pose history. Nothing here reads scene truth."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import cv2,json,numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
from cam import *
N=48;aa=np.arange(N)*2*np.pi/N;D=np.array([np.cos(aa),np.sin(aa)])
MARGIN=.5;MCAD=2.   # px outward correction of SAM edges, tuned on dev trajectories only
def outline(m,mg=None):
 """Hull support in 48 directions + which directions are supported by a real (non image-border) contour."""
 q=cv2.convexHull(cv2.findNonZero(m.astype('uint8')))[:,0,:].astype(float)
 s=(q-C)@D;j=s.argmax(0);p=q[j]
 ok=(p[:,0]>2)&(p[:,0]<W-3)&(p[:,1]>2)&(p[:,1]<H-3)
 return s.max(0)+(MARGIN if mg is None else mg),ok
def rays(uv,R):return np.c_[(np.atleast_2d(uv)-C)/F,np.ones(len(np.atleast_2d(uv)))]@R.T
def tri(ul,vl,ur,vr,P,R):
 d=max(ul-ur,1.);return P-B/2*R[:,0]+rays([[ul,(vl+vr)/2]],R)[0]*F*B/d
def bb(m):
 x,y,w,h=cv2.boundingRect(m.astype('uint8'));return x,y,w,h
def clipped(m):return m[[0,1,-2,-1]].any() or m[:,[0,1,-2,-1]].any()
def width_at(ms,P,R,X):
 """Outer diameter at world point X on the axis, from the mask chord through its projection."""
 out=[]
 for i,m in enumerate(ms):
  uv,z=project(X,P,R,i);a=(R.T@np.array([0,0,1.]))[:2];n=np.array([a[1],-a[0]]);n/=np.linalg.norm(n)
  t=np.arange(-700,701)*.5;p=uv[0]+t[:,None]*n;q=np.rint(p).astype(int);ok=(q[:,0]>=0)&(q[:,0]<W)&(q[:,1]>=0)&(q[:,1]<H)
  v=np.zeros(len(t),bool);v[ok]=m[q[ok,1],q[ok,0]]
  if not v[700]:continue
  l=700-np.argmax(~v[:701][::-1]) if (~v[:701]).any() else 0;r=700+np.argmax(~v[700:]) if (~v[700:]).any() else 1400
  if not(ok[l] and ok[r]):continue
  e=rays([uv[0]+(t[l]-MARGIN)*n,uv[0]+(t[r]+MARGIN)*n],R);e/=np.linalg.norm(e,axis=1)[:,None]
  h=np.arccos(np.clip(e[0]@e[1],-1,1))/2;out.append(2*np.linalg.norm(X-eyes(P,R)[i])*np.sin(h))
 return float(np.mean(out)) if out else None
def result(x,y,z0,z1,d,**k):
 return dict(ok=True,g=[float(x),float(y),float(z0+.35*(z1-z0))],zb=float(z0),zt=float(z1),diam=d,**k)
def axis(ms,P,R):
 """CV-004 centre line: midpoints of both silhouettes at 61 relative heights, median disparity."""
 mids=[];vs=[]
 for m in ms:
  q=np.flatnonzero(m.any(1));a=m[q];mid=(a.argmax(1)+W-1-a[:,::-1].argmax(1))/2
  s=np.linspace(0,len(q)-1,61);mids.append(np.interp(s,np.arange(len(q)),mid));vs.append(q[0]+s)
 d=np.median(mids[0]-mids[1])
 if d<=2:return dict(ok=False,reason='disparity')
 v=(vs[0]+vs[1])/2
 X=P-B/2*R[:,0]+rays(np.c_[mids[0],v],R)*(F*B/d)
 xy=np.median(X[:,:2],axis=0)
 # bottom silhouette row = near edge of the base; top row = far rim edge when seen from above, near edge otherwise
 z=[];o=P-B/2*R[:,0];hd=np.linalg.norm(xy-o[:2])
 for j in (0,-1):
  k=[0,-1][j];w=np.mean([m[np.flatnonzero(m.any(1))[-8 if j else 7]].sum() for m in ms])/2/F*np.linalg.norm(np.r_[xy,X[j,2]]-P)
  r=rays([[mids[0][j],v[j]]],R)[0];r=r/np.linalg.norm(r[:2]);z.append(o[2]+(hd+(w if j==0 and r[2]<0 else -w))*r[2])
 z1,z0=z;g=np.r_[xy,z0+.35*(z1-z0)]
 return result(*xy,z0,z1,width_at(ms,P,R,g))
def fs(ms,disp,P,R,start):
 """Median FoundationStereo depth on the body + own mask radius -> axis."""
 s=start;g=np.array(s['g']) if s['ok'] else None
 if g is None:return s
 uv,_=project(g,P,R,0);w=width_at(ms,P,R,g)
 if w is None:return dict(ok=False,reason='width')
 px=w*F/max(np.linalg.norm(g-P),1)/2
 yy,xx=np.mgrid[:H,:W];sel=ms[0]&(abs(xx-uv[0,0])<.35*px)&(abs(yy-uv[0,1])<.35*px)
 if sel.sum()<20:return dict(ok=False,reason='body')
 d=float(np.median(disp[sel]))
 if d<=2:return dict(ok=False,reason='disparity')
 o=P-B/2*R[:,0];r=rays(uv,R)[0];h=np.r_[r[:2],0];X=o+r*F*B/d
 for _ in range(4):   # width in mm scales with the depth we just measured
  c=X+h/np.linalg.norm(h)*w/2;w2=width_at(ms,P,R,c)
  if w2 is None:return dict(ok=False,reason='width')
  w=w2
 sc=np.linalg.norm(c[:2]-o[:2])/np.linalg.norm(g[:2]-o[:2])
 return result(*c[:2],o[2]+(s['zb']-o[2])*sc,o[2]+(s['zt']-o[2])*sc,w)
def lm(obs,points,p,prior,iters=25):
 """Robust hull-support fit. obs: list of (P,R,[support,ok]x2). points(p)->X, dX/dp"""
 best=(np.inf,p)
 lam=1e-3
 def ev(p,jac=True):
  X,dX=points(p);e=[];J=[]
  for P,R,fe in obs:
   for i,(s,ok) in enumerate(fe):
    q=(X-eyes(P,R)[i])@R;z=np.maximum(q[:,2],20);uv=q[:,:2]*(F/z[:,None]);l=uv@D;j=l.argmax(0);k=np.arange(N)
    e.append((l[j,k]-s)[ok])
    if jac:
     g=(np.c_[D.T*F,-l[j,k]]/z[j,None])@R.T
     J.append(np.einsum('ij,ijk->ik',g,dX[j])[ok])
  return np.concatenate(e),np.concatenate(J) if jac else None
 def cost(e,p):return 1.5**2*2*(np.sqrt(1+(e/1.5)**2)-1).sum()+prior(p)[0]
 e,J=ev(p);c=cost(e,p)
 for _ in range(iters):
  w=1/np.sqrt(1+(e/1.5)**2);_,g0,A0=prior(p)
  A=(J.T*w)@J+A0;b=(J.T*w)@e+g0
  while True:
   st=-np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-6),b);p2=p+st;e2,J2=ev(p2);c2=cost(e2,p2)
   if c2<c or lam>1e5:break
   lam*=6
  if c2>=c:break
  done=c-c2<1e-4*c;p,e,J,c=p2,e2,J2,c2;lam=max(lam/6,1e-7)
  if done:break
 return p,c,float(np.median(abs(e))),len(e)
K=12;TT=np.linspace(0,1,K);SS=np.array([np.cos(aa),np.sin(aa)]).T
def nocad(obs,s,ms,P,R,prev=None):
 """Unknown vertical body of revolution: x,y,z0,z1 and 12 radii, all views jointly."""
 def pts(p):
  r=np.repeat(p[4:],N)[:,None];z=np.repeat(p[2]+(p[3]-p[2])*TT,N);c=np.tile(SS,(K,1));X=np.c_[p[:2]+r*c,z]
  J=np.zeros((K*N,3,4+K));J[:,0,0]=J[:,1,1]=1;t=np.repeat(TT,N);J[:,2,2]=1-t;J[:,2,3]=t
  j=np.repeat(np.arange(K),N);J[np.arange(K*N),0,4+j]=c[:,0];J[np.arange(K*N),1,4+j]=c[:,1];return X,J
 L=np.zeros((K-2,4+K))
 for i in range(K-2):L[i,4+i:7+i]=[1,-2,1]
 A=L.T@L*.02
 def prior(p):
  neg=np.minimum(p[4:]-5,0);g=A@p;g[4:]+=neg*10;Q=A.copy();Q[range(4,4+K),range(4,4+K)]+=10*(neg<0);return .5*p@A@p+5*(neg**2).sum(),g,Q
 p0=prev if prev is not None else np.r_[s['g'][:2],s['zb'],s['zt'],np.full(K,(s['diam'] or 60)/2)]
 p,c,res,n=lm(obs,pts,p0,prior)
 g=np.r_[p[:2],p[2]+.35*(p[3]-p[2])]
 return result(*p[:4],width_at(ms,P,R,g),res=res),p
_d=np.load(Path(__file__).resolve().parents[1]/'repro25/cad.npz');CAD={}
for n in _d.files:
 if n.endswith('_f'):continue
 v=_d[n].copy();v-=np.r_[(v[:,:2].max(0)+v[:,:2].min(0))/2,v[:,2].min()];h=v[ConvexHull(v).vertices]
 f=_d[n+'_f'];e=np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]];ht=v[:,2].max();q=.35*ht;a,b=v[e[:,0],2],v[e[:,1],2];m=(a-q)*(b-q)<0
 w=((q-a[m])/(b[m]-a[m]))[:,None];o=v[e[m,0],:2]*(1-w)+v[e[m,1],:2]*w
 CAD[n]=(h,ht,2*np.linalg.norm(o,axis=1).max())
def cad(obs,s,only=None):
 """Known-shape library: pick by fit residual among the closest three sizes; pose = x,y,z,yaw, upright."""
 hh=s['zt']-s['zb'];cand=only or sorted(CAD,key=lambda n:abs(np.log(max(hh,5)/CAD[n][1])))[:3];best=None
 for n in cand:
  V,ht,dm=CAD[n]
  for y0 in (0,2.1,4.2):
   def pts(p):
    c,q=np.cos(p[3]),np.sin(p[3]);X=np.c_[V[:,0]*c-V[:,1]*q,V[:,0]*q+V[:,1]*c,V[:,2]];J=np.zeros((len(V),3,4));J[:,[0,1,2],[0,1,2]]=1
    J[:,0,3]=-X[:,1]*30;J[:,1,3]=X[:,0]*30;return X+p[:3],np.concatenate([J[:,:,:3],J[:,:,3:]/30],2)
   A=np.diag([1e-6,1e-6,1e-6,30.])
   p,c,res,k=lm(obs,pts,np.r_[s['g'][:2],s['zb'],y0],lambda p:(0.,np.zeros(4),A),18)
   if best is None or c/k<best[0]:best=(c/k,n,p,res)
 _,n,p,res=best;return result(*p[:2],p[2],p[2]+CAD[n][1],float(CAD[n][2]),name=n,res=res)

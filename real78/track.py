"""Shape-aware association. pick2 replaces loop.py pick(); the fit (est2.solve) is untouched."""
from geo import *
PAR=dict(lam=.5,gate=.55,row=.12,pair=.5)
def hull(m):
 q=cv2.findNonZero(m.astype('uint8'));return cv2.convexHull(q)[:,0,:].astype(float)
def ctr(h):a,b=h.min(0),h.max(0);return (a+b)/2,b-a
def poly_iou(a,b,shift=None):
 """IoU of convex polygons after moving b by shift"""
 b=b if shift is None else b+shift;n,_=cv2.intersectConvexConvex(a.astype('f'),b.astype('f'));A,B2=cv2.contourArea(a.astype('f')),cv2.contourArea(b.astype('f'));return n/max(A+B2-n,1e-6)
def predict(p,P,R):
 X,_=est2.body(p);o=[]
 for i in(0,1):o.append(cv2.convexHull(project(X,P,R,i)[0].astype('f'))[:,0,:].astype(float))
 return o
def pick2(ep,ms,P,R,par=PAR):
 L,Rr=ms
 if not len(L) or not len(Rr):return None,'no_mask'
 hl,hr=[hull(m) for m in L],[hull(m) for m in Rr];cl,cr=[ctr(h) for h in hl],[ctr(h) for h in hr];first=ep.get('p') is None
 if first:
  u=np.array(ep['click']);x,y=np.rint(u).astype(int);ins=[bool(m[y,x]) if 0<=y<m.shape[0] and 0<=x<m.shape[1] else False for m in L];d=np.linalg.norm([c[0]-u for c in cl],axis=1)-1e4*np.array(ins);i=int(d.argmin())
  if not ins[i] and d[i]>60:return None,'click_missed'
  I=[i];A=np.zeros((2,max(len(L),len(Rr))))
 else:
  Q=predict(ep['p'],P,R);S=[];A=[]
  for e,(H2,CC) in enumerate(((hl,cl),(hr,cr))):
   c,z=ctr(Q[e]);old=ep['vis'][e];zc=(ep['X']-eyes(P,R)[e])@R[:,2];sc=ep['z'][e]/zc;oh=(old-ctr(old)[0])*sc;a=[];s=[]
   for h,(k,_) in zip(H2,CC):
    v=max(poly_iou(h,Q[e],k-c),poly_iou(h,oh,k));t=c+ep['off2'][e]*sc
    a.append(v);s.append(v-par['lam']*min(np.linalg.norm(k-c),np.linalg.norm(k-t))/np.sqrt(z[0]*z[1]))
   A.append(a);S.append(s)
  I=range(len(L))
 best=(-9,None)
 for i in I:
  for j in range(len(Rr)):
   dx=cl[i][0][0]-cr[j][0][0];dy=abs(cl[i][0][1]-cr[j][0][1]);h=max(cl[i][1][1],cr[j][1][1])
   if dx<2 or dy>par['row']*h+6:continue
   s=par['pair']*poly_iou(hl[i],hr[j],np.array([dx,0]))
   if not first:s+=S[0][i]+S[1][j]
   if s>best[0]:best=(s,(i,j))
 if best[1] is None:return None,'no_pair'
 i,j=best[1]
 if first:
  if best[0]<par['pair']*par['gate']:return None,'no_pair'
 elif min(A[0][i],A[1][j])<par['gate'] or min(S[0][i],S[1][j])<par['gate']-par['lam']*par.get('far',1.):return None,'shape_gate'
 return (L[i],Rr[j]),''
def remember(ep,ms,r,pv,P,R):
 p=pv[pv['best']];ep['p']=p;ep['X']=np.r_[r['g'][:2],(r['zb']+r['zt'])/2];ep['vis']=[hull(m) for m in ms];Q=predict(p,P,R);ep['off2']=[ctr(h)[0]-ctr(q)[0] for h,q in zip(ep['vis'],Q)];ep['z']=[(ep['X']-e)@R[:,2] for e in eyes(P,R)]
def windows(s,o,mode):
 V=[k for k in range(150) if T[s,k][o]['L']['vis'] and T[s,k][o]['R']['vis']]
 if mode:V=np.random.default_rng(mode*1000+S.index(s)*10+O.index(o)).permutation(V).tolist()
 return [V[i:i+8] for i in range(0,len(V)-7,8)]
def seq2(a):
 s,o,mode,w,ks,new,par=a;ep=dict(last=None);obs=[];pv=None;out=[]
 for i,k in enumerate(ks):
  P,R=pose(T[s,k][o])
  if ep['last'] is None:ep['click']=project(np.array([0,0,.35*HT[o]]),P,R,0)[0][0]
  M=masks(s,k,o,'g35');t=time.perf_counter();ms,why=pick2(ep,M,P,R,par) if new else pick(ep,M,P,R);dt=time.perf_counter()-t;r=dict(ok=False,reason=why);ch=ms
  if ms and ep['last'] and any(est.clipped(x) for x in ms):r['reason']='cropped';ms=None
  if ms:
   try:
    a0=est.axis(ms,P,R);r=a0
    if a0['ok']:
     r,pv2=est2.solve(obs+[(P,R,[est.outline(x) for x in ms])],ep['last'] or a0,pv,0.)
     if plaus(r,P,R):pv=pv2;obs.append((P,R,[est.outline(x) for x in ms]))
     else:r=dict(ok=False,reason='implausible')
   except (np.linalg.LinAlgError,ValueError,FloatingPointError,IndexError) as x:r=dict(ok=False,reason='solver')
  if r['ok']:
   ep['last']=r;X=np.r_[r['g'][:2],(r['zb']+r['zt'])/2];ep['off']=[(lambda x,y,w,h:np.array([x+w/2,y+h/2]))(*est.bb(q))-project(X,P,R,j)[0][0] for j,q in enumerate(ms)]
   if new:remember(ep,ms,r,pv,P,R)
  l=ep['last'];G=ref(s,k,o);out.append(dict(s=s,o=o,mode=mode,w=w,i=i,k=k,m='new' if new else 'old',used=len(obs),fresh=r['ok'],reason=r.get('reason',''),iou=[iou(x,y) for x,y in zip(ch,G)] if ch else None,pick_ms=dt*1e3,ok=l is not None,**(err(l,o,P,R) if l else {})))
 return out
def summ(L,tag):
 g=[v for v in L];e=np.array([v[-1]['e'] if v[-1]['ok'] else np.inf for v in g]);c=[r for v in g for r in v if r['iou']];wr=sum(min(r['iou'])<.3 for r in c);print(f"{tag:26} n{len(g):4} med {np.median(e):5.1f} p90 {np.percentile(e,90):6.1f} <=5 {(e<=5).mean():.3f} <=10 {(e<=10).mean():.3f} >50mm {(e>50).sum():3} | frames wrong {wr}/{len(c)} skipped {sum(not r['fresh'] for v in g for r in v)} used {np.mean([v[-1]['used'] for v in g]):.1f}")
def go(scenes,modes,par=PAR,which=(0,1)):
 J=[(s,o,m,w,ks,n,par) for n in which for m in modes for s in scenes for o in O for w,ks in enumerate(windows(s,o,m))]
 with ProcessPoolExecutor(20) as x:return list(x.map(seq2,J,chunksize=2))
if __name__=='__main__':
 L=go(['checkered','plain'],[0])
 for m in('old','new'):summ([v for v in L if v[0]['m']==m],'dev '+m)
 for lam in(.25,.5,1.):
  for gate in(.4,.55,.7):
   summ(go(['checkered','plain'],[0],dict(PAR,lam=lam,gate=gate),(1,)),f'lam{lam} gate{gate}')

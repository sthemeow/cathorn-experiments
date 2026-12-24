"""python score74.py DIR jobs|score. Frozen: partner IoU >=.40, whole-image agreement .50, box support .30"""
import csv,base64
from pair72 import *
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'.')
TAU=.4;p=Path(sys.argv[1])
def cov(m,b):
 l,t,r,h=np.rint(b[:4]).astype(int);a=m[max(0,t):h,max(0,l):r];return float(a.mean()) if a.size else 0.
def text(k):
 I={e:load(p,k,e) for e in 'LR'};t=time.perf_counter();s=dict(zip('LR',scores(I['L'],I['R'])));dt=time.perf_counter()-t
 return I,s,dt
def plan(k):
 I,s,dt=text(k);b=np.load(p/f'{k}.npz');o={}
 for e in 'LR':
  a=b[e.lower()+'b'];T=union(I[e],s[e]>=0);TS=union(I[e],s[e]>=TAU)
  o[e]=dict(a=a,T=T,TS=TS,T35=union(I[e],[x[1]>=.35 for x in I[e]]),TB=union(I[e],[x[1]>=.35 and q>=TAU for x,q in zip(I[e],s[e])]),y=a[[cov(T,x)>=.3 for x in a]] if len(a) else a,yS=a[[cov(TS,x)>=.3 for x in a]] if len(a) else a)
 return I,s,dt,o,float(b['seconds'])
key=lambda k,e,b:(k,e,json.dumps(b.tolist()))
def jl(k):
 o=plan(k)[3];return [[k,e,b.tolist()] for e in 'LR' for b in(o[e]['a'],o[e]['y'],o[e]['yS']) if len(b)]
J={}
def bf(m,g,r=1):
 K=np.ones((3,3),'uint8');f=lambda x:x.astype('uint8')-cv2.erode(x.astype('uint8'),K,borderType=cv2.BORDER_CONSTANT,borderValue=0);a,b=f(m)>0,f(g)>0
 q=lambda x,y:(x&(cv2.dilate(y.astype('uint8'),K)>0)).sum()/max(1,x.sum());P,Q=q(a,b),q(b,a);return 100*2*P*Q/max(1e-9,P+Q)
def one(k):
 I,s,dt,o,ds=plan(k);f=FR[k];rows=[]
 def got(e,b):
  z=np.load(p/'box'/f'{J[key(k,e,b)]}.npz');m=np.unpackbits(z['m'],axis=-1).astype(bool);return [(x,float(c),'') for x,c in zip(m,z['s'])],float(z['sec'])
 def rule(T,ykey,stereo):
  """whole-image check, then per-box support, then whole-image check again; stereo also vets box instances"""
  S={};sec={'L':0.,'R':0.};
  for e in 'LR':S[e]=got(e,o[e]['a'])[0] if len(o[e]['a']) else []
  def masks(S):
   if stereo:q=dict(zip('LR',scores(S['L'],S['R'])));return {e:union(S[e],q[e]>=TAU) for e in 'LR'}
   return {e:union(S[e],[1]*len(S[e])) for e in 'LR'}
  M=masks(S);out={};S2=dict(S);redo={}
  for e in 'LR':
   x=o[e][T];back=not len(o[e]['a']) or iou(M[e],x)<50
   redo[e]=not back and len(o[e][ykey])<len(o[e]['a'])
   if redo[e]:S2[e],sec[e]=got(e,o[e][ykey]) if len(o[e][ykey]) else ([],0.)
   out[e]=x if back else None
  if any(redo.values()):M=masks(S2)
  st={}
  for e in 'LR':
   if out[e] is not None:st[e]='fallback'
   elif iou(M[e],o[e][T])<50:out[e]=o[e][T];st[e]='fallback2'
   else:out[e]=M[e];st[e]='redo' if redo[e] else 'box'
  return out,st,sec
 A,sa,ta=rule('T','y',False);Bm,sb,tb=rule('TS','yS',True)
 for e in 'LR':
  g=cv2.imread(str(p/f[{'L':'mask','R':'mask_right'}[e]]),0)>0;idm=cv2.imread(str(p/f"{k}_id_{'left' if e=='L' else 'right'}.png"),0)
  r=dict(id=k,layout=f['layout'],cond=f['cond'],eye=e,distractors=json.dumps([d[0] for d in f['distractors']]),distractor_px=json.dumps([int((idm==v).sum()) for v in range(4,8)]),angle=f['angle'],range_m=round(f['range_m'],4),positions=json.dumps(f['positions']),boxes=len(o[e]['a']),instances=len(I[e]),dropped=int((s[e]<TAU).sum()),
   dropped_true=sum(int(np.count_nonzero(x[0]&g)/np.count_nonzero(x[0])>=.5) for x,q in zip(I[e],s[e]) if q<TAU),partner=json.dumps([round(float(q),3) for q in s[e]]),scores=json.dumps([round(x[1],3) for x in I[e]]),purity=json.dumps([round(np.count_nonzero(x[0]&g)/np.count_nonzero(x[0]),3) for x in I[e]]),
   rule=sa[e],rule_stereo=sb[e],render_pair_s=f['render_s'],dino_pair_s=ds,text_eye_s=json.load(open(p/'gpu'/f'{k}_{e}.json'))['sec'],box_eye_s=got(e,o[e]['a'])[1] if len(o[e]['a']) else 0,redo_s=ta[e],redo_stereo_s=tb[e],pair_check_ms=dt*1e3)
  for n,m in(('text',o[e]['T']),('score35',o[e]['T35']),('stereo',o[e]['TS']),('both',o[e]['TB']),('rule',A[e]),('rule_pair',Bm[e])):
   r[n+'_iou']=iou(m,g);r[n+'_bf']=bf(m,g);r[n+'_fp']=int((m&~g).sum());r[n+'_fn']=int((g&~m).sum());r[n+'_fp_distractor']=json.dumps([int((m&(idm==v)).sum()) for v in range(4,8)])
  rows.append((r,{n:m for n,m in(('text',o[e]['T']),('score35',o[e]['T35']),('stereo',o[e]['TS']),('both',o[e]['TB']),('rule',A[e]),('rule_pair',Bm[e]))},g))
 return rows
FR={r['id']:r for r in map(json.loads,open(p/'frames.jsonl'))}
if __name__=='__main__':
 if sys.argv[2]=='jobs':
  with ProcessPoolExecutor(12) as x:a=[j for o in x.map(jl,FR) for j in o]
  u=list({json.dumps(j):j for j in a}.values());json.dump(u,open(p/'jobs.json','w'));print(len(u));sys.exit()
 J={(k,e,json.dumps(b)):i for i,(k,e,b) in enumerate(json.load(open(p/'jobs.json')))}
 with ProcessPoolExecutor(12) as x:out=[r for o in x.map(one,FR) for r in o]
 rows=[r[0] for r in out]
 with open(p/'all.csv','w') as h:w=csv.DictWriter(h,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
 import pickle;pickle.dump(out,open(p/'out.pkl','wb'))
 N='text score35 stereo both rule rule_pair'.split()
 for c in('clean','clutter'):
  Q=[r for r in rows if r['cond']==c];A=lambda k:np.array([r[k] for r in Q],float);print('==',c,len(Q))
  for n in N:print(f'{n:10} IoU {A(n+"_iou").mean():.2f} min {A(n+"_iou").min():.2f} BF {A(n+"_bf").mean():.2f} <90 {(A(n+"_iou")<90).sum()} fp {int(A(n+"_fp").sum())} fn {int(A(n+"_fn").sum())} distractor {np.sum([json.loads(r[n+"_fp_distractor"]) for r in Q],0).tolist()}')
  for a,b in(('text','score35'),('text','stereo'),('score35','stereo'),('score35','both'),('score35','rule')):
   d=A(b+'_iou')-A(a+'_iou');L=d.reshape(-1,2).mean(1);bs=np.random.default_rng(0).choice(L,(10000,len(L))).mean(1);print(a,'->',b,'mean %.2f CI %.2f %.2f'%(d.mean(),*np.percentile(bs,[2.5,97.5])),'better',(d>.01).sum(),'worse',(d<-.01).sum(),'min %.2f max %.2f'%(d.min(),d.max()))
  bad=[(q,v,x) for r in Q for q,v,x in zip(json.loads(r['purity']),json.loads(r['partner']),json.loads(r['scores'])) if q<.5]
  print('wrong regions',len(bad),'of',int(A('instances').sum()),'stereo catches',sum(v<TAU for _,v,_ in bad),'score35 catches',sum(x<.35 for *_,x in bad),'stereo drops true',int(A('dropped_true').sum()),{c:round(float(np.median(A(c))),4) for c in('render_pair_s','dino_pair_s','text_eye_s','box_eye_s','pair_check_ms')})
 for r in rows:
  if min(r['score35_iou'],r['stereo_iou'])<88:print(r['id'],r['eye'],[round(r[n+'_iou'],1) for n in N],r['distractors'],r['partner'],r['scores'],r['purity'])

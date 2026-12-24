"""Text-only holdout. Frozen on run74: prompt 'glass beaker' only, score >= .60. python hold74.py DIR"""
import json,sys,csv,pickle
from pair72 import *
from score74 import bf
from concurrent.futures import ProcessPoolExecutor
p=Path(sys.argv[1]);N='text score35 beaker35 beaker60 beaker60_pair'.split()
def one(f):
 I={e:load(p,f['id'],e) for e in 'LR'};s=dict(zip('LR',scores(I['L'],I['R'])));o=[]
 for e,side,mk in(('L','left','mask'),('R','right','mask_right')):
  g=cv2.imread(str(p/f[mk]),0)>0;idm=cv2.imread(str(p/f"{f['id']}_id_{side}.png"),0);b=[x[2]=='glass beaker' for x in I[e]];c=[x[1] for x in I[e]]
  M=dict(text=union(I[e],[1]*len(b)),score35=union(I[e],[v>=.35 for v in c]),beaker35=union(I[e],[q and v>=.35 for q,v in zip(b,c)]),beaker60=union(I[e],[q and v>=.6 for q,v in zip(b,c)]),beaker60_pair=union(I[e],[q and v>=.6 and z>=.4 for q,v,z in zip(b,c,s[e])]))
  r=dict(id=f['id'],layout=f['layout'],cond=f['cond'],eye=e,angle=f['angle'],range_m=round(f['range_m'],4),distractors=json.dumps([d[0] for d in f['distractors']]),scores=json.dumps([round(v,3) for v in c]),prompts=json.dumps([x[2] for x in I[e]]),render_pair_s=f['render_s'],text_eye_s=json.load(open(p/'gpu'/f"{f['id']}_{e}.json"))['sec'])
  for v in(1,2,3):r[f'glass{v}_px']=int((idm==v).sum())
  for n in N:
   m=M[n];r[n+'_iou']=iou(m,g);r[n+'_bf']=bf(m,g);r[n+'_fp']=int((m&~g).sum());r[n+'_fn']=int((g&~m).sum());r[n+'_distractor']=int((m&(idm>3)).sum())
   for v in(1,2,3):r[f'{n}_recall{v}']=round(float((m&(idm==v)).sum()/max(1,(idm==v).sum())),4)
  o.append((r,M,g))
 return o
if __name__=='__main__':
 with ProcessPoolExecutor(12) as x:out=[r for o in x.map(one,map(json.loads,open(p/'frames.jsonl'))) for r in o]
 pickle.dump(out,open(p/'hold.pkl','wb'));R=[o[0] for o in out]
 with open(p/'hold.csv','w') as h:w=csv.DictWriter(h,fieldnames=R[0],lineterminator='\n');w.writeheader();w.writerows(R)
 for c in('clean','clutter'):
  Q=[r for r in R if r['cond']==c];A=lambda k:np.array([r[k] for r in Q],float);print('==',c,len(Q))
  for n in N:
   lost=sum(r[f'{n}_recall{v}']<.5 for r in Q for v in(1,2,3) if r[f'glass{v}_px']>=200)
   print(f"{n:14} IoU {A(n+'_iou').mean():.2f} min {A(n+'_iou').min():.2f} BF {A(n+'_bf').mean():.2f} <90 {(A(n+'_iou')<90).sum()} fp {int(A(n+'_fp').sum())} distractor {int(A(n+'_distractor').sum())} fn {int(A(n+'_fn').sum())} lost vessels {lost}")
  for a,b in(('score35','beaker35'),('score35','beaker60'),('beaker35','beaker60'),('beaker60','beaker60_pair')):
   d=A(b+'_iou')-A(a+'_iou');L=d.reshape(-1,2).mean(1);bs=np.random.default_rng(0).choice(L,(10000,len(L))).mean(1);print(a,'->',b,'mean %.2f CI %.2f %.2f'%(d.mean(),*np.percentile(bs,[2.5,97.5])),'better',(d>.01).sum(),'worse',(d<-.01).sum(),'min %.2f max %.2f'%(d.min(),d.max()))
  print('sec',np.median(A('text_eye_s')),np.median(A('render_pair_s')))
 for r in sorted(R,key=lambda r:r['beaker60_iou'])[:10]:print(r['id'],r['eye'],[round(r[n+'_iou'],1) for n in N],r['distractors'],[[r[f'glass{v}_px'],r[f'beaker60_recall{v}']] for v in(1,2,3)],[(a[6:7] and 'B' or 'G',b) for a,b in zip(json.loads(r['prompts']),json.loads(r['scores']))])

import json,numpy as np
from collections import Counter,defaultdict
from geo import T,pose,HT,project,B
O=['glass','little_bottle','wine_glass','coffee_cup','candle_holder'];Z=dict(zip(O,['水杯','小瓶','高脚杯','咖啡杯','烛台']))
S1=json.load(open('g/single.json'));SQ=json.load(open('g/seq.json'));FS=json.load(open('g/fs.json')) if __import__('os').path.exists('g/fs.json') else []
ix={(r['s'],r['k'],r['o'],r['src'],r['m']):r for r in S1}
def q(L,n=None):
 e=np.array([r['e'] if r and r.get('ok') else np.inf for r in L]);n=len(e)
 return dict(n=n,out=int(np.isfinite(e).sum()),med=float(np.median(e)),p90=float(np.percentile(e,90,method='lower')),le5=int((e<=5).sum()),le10=int((e<=10).sum()))
def g3(r,s,k,o):
 """recover estimate in object frame from stored error components"""
 P,R=pose(T[s,k][o]);g=np.array([0,0,.35*HT[o]]);f=(g-P)/np.linalg.norm(g-P);h=np.r_[f[:2],0];h/=np.linalg.norm(h);l=np.cross(h,[0,0,1.]);return r['along']*h+r['lat']*l+np.r_[0,0,r['height']]
if __name__=='__main__':
 W=defaultdict(list)
 for r in SQ:W[r['s'],r['o'],r['w'],r['src']].append(r)
 res={}
 for sc in('g35','ref'):
  for oo in [None]+O:
   w=[v for k,v in W.items() if k[3]==sc and oo in(None,k[1])];row={}
   for n in(1,2,4,8):
    row[f'fuse{n}']=q([v[n-1] for v in w])
    med=[];last=[]
    for v in w:
     G=[g3(ix[r['s'],r['k'],r['o'],sc,'robust'],r['s'],r['k'],r['o']) for r in v[:n] if ix[r['s'],r['k'],r['o'],sc,'robust']['ok']]
     med.append(dict(ok=bool(G),e=float(np.linalg.norm(np.median(G,0))) if G else None));last.append(ix[v[n-1]['s'],v[n-1]['k'],v[n-1]['o'],sc,'robust'])
    row[f'median{n}']=q(med);row[f'single{n}']=q(last)
   # paired
   if oo is None:
    a=np.array([v[7]['e'] if v[7]['ok'] else np.inf for v in w]);b=np.array([x['e'] if x['ok'] else np.inf for x in last]);c=np.array([x['e'] for x in med]);print(sc,'fuse better than own 8th single',(a<b).sum(),'than median',(a<c).sum(),'of',len(a))
   res[f'{sc}/{oo or "all"}']=row;print(sc,oo,{k:(v['n'],round(v['med'],1),round(v['p90'],1),v['le5'],v['le10']) for k,v in row.items() if k[-1] in'18'})
 fs={}
 keys={(r['s'],r['k'],r['o']) for r in FS if r['vis']}
 for oo in ([None]+O if FS else []):
  k=[x for x in sorted(keys) if oo in(None,x[2])];f={m:[r for r in FS if r['vis'] and r['m']==m and oo in(None,r['o'])] for m in('fsraw','fsgray')}
  row={m:q(v) for m,v in f.items()}|{m:q([ix[(*x,'g35',m)] for x in k]) for m in('axis','nocad1','robust')};fs[oo or 'all']=row;print(oo,{a:(b['n'],round(b['med'],1),round(b['p90'],1),b['le5'],b['le10']) for a,b in row.items()})
 one={}
 for sc in('g35','ref','b60'):
  for m in('axis','nocad1','robust'):
   for oo in[None]+O:one[f'{sc}/{m}/{oo or "all"}']=q([r for r in S1 if r['vis'] and r['src']==sc and r['m']==m and oo in(None,r['o'])])
   print(sc,m,one[f'{sc}/{m}/all'])
 # mask overlap vs error, scene split, hidden
 A=[r for r in S1 if r['vis'] and r['src']=='g35' and r['m']=='robust']
 for a,b in((0,.8),(.8,.9),(.9,.95),(.95,1.01)):print('iou',a,b,q([r for r in A if r['iou'] and a<=min(r['iou'])<b]))
 for s in('checkered','flowered','plain','without'):print(s,q([r for r in A if r['s']==s]),q([v[7] for k,v in W.items() if k[0]==s and k[3]=='g35']))
 for a,b in((0,850),(850,1000),(1000,3000)):print('dist',a,b,q([r for r in A if a<=r['dist']<b]))
 print('dist range',min(r['dist'] for r in A),max(r['dist'] for r in A),'roll',np.percentile([abs(r['roll']) for r in A],[50,90]),'pitch',np.percentile([r['pitch'] for r in A],[5,50,95]))
 print('worst fused',sorted([(round(v[7]['e']),*k[:3],v[7]['hyp'],[round(min(r['iou']),2) if r['iou'] else r['reason'] for r in v]) for k,v in W.items() if k[3]=='g35'],reverse=True)[:14])
 tm=[json.load(open('fs/time.json'))] if FS else [{0:0}];print('fs time',np.median(list(tm[0].values())))
 if FS:
  fin=lambda d:{k:fin(v) if isinstance(v,dict) else None if v==np.inf else v for k,v in d.items()}
  json.dump(fin(dict(seq=res,fs=fs,one=one)),open('g/stats.json','w'))

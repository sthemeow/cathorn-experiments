"""8 frames from one side only: for each scene/object take a reference frame, use its 8 nearest-azimuth visible frames (self included). frozen estimator, order by azimuth distance."""
from geo import *
def az(s,k,o):
 P,_=pose(T[s,k][o]);return np.arctan2(P[1],P[0])
def f(a):
 s,o,i=a;V=[k for k in range(150) if T[s,k][o]['L']['vis'] and T[s,k][o]['R']['vis']];k0=V[i*len(V)//18];A={k:az(s,k,o) for k in V};d={k:abs((A[k]-A[k0]+np.pi)%(2*np.pi)-np.pi) for k in V};ks=sorted(V,key=lambda k:d[k])[:8]
 import geo
 x=run(s,o,i,'g35',ks);span=2*np.degrees(max(d[k] for k in ks))
 return [dict(r,span=float(span)) for r in x]
src2=open('geo.py').read();b=src2[src2.index('def seq(a):'):src2.index("if __name__")].replace('def seq(a):\n s,o,w,sc=a;ks=[k for k in range(150) if T[s,k][o][\'L\'][\'vis\'] and T[s,k][o][\'R\'][\'vis\']][w*8:w*8+8];','def run(s,o,w,sc,ks):\n ');assert 'def run' in b;exec(b)
if __name__=='__main__':
 J=[(s,o,i) for i in range(18) for s in S for o in O]
 with ProcessPoolExecutor(20) as x:L=[r for l in x.map(f,J) for r in l]
 json.dump(L,open('g/sector.json','w'))
 for i in(0,1,3,7):
  for o in[None]+O:
   A=[r for r in L if r['i']==i and o in(None,r['o'])];e=np.array([r['e'] if r['ok'] else np.inf for r in A]);print(i+1,o,len(e),np.median(e).round(1),np.percentile(e,90).round(1),(e<=5).sum(),'along',np.median([r['along'] for r in A if r['ok']]).round(1),end=' | ')
  print()
 print('span',np.percentile([r['span'] for r in L],[5,50,95]))
 # spread of the main windows
 Q=json.load(open('g/seq.json'));from collections import defaultdict;W2=defaultdict(list)
 for r in Q:
  if r['src']=='g35':W2[r['s'],r['o'],r['w']].append(r)
 sp=[]
 for (s,o,w),v in W2.items():
  a=np.sort(np.degrees([az(s,r['k'],o) for r in v]))%360;a=np.sort(a);gap=np.max(np.r_[np.diff(a),a[0]+360-a[-1]]);sp.append((360-gap,v[7]['e']))
 sp=np.array(sp);print('window span',np.percentile(sp[:,0],[5,50,95]));
 for lo,hi in((0,120),(120,200),(200,361)):
  m=(sp[:,0]>=lo)&(sp[:,0]<hi);print(lo,hi,m.sum(),np.median(sp[m,1]) if m.any() else None)

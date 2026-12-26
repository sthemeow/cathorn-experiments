import json
H=json.load(open('g/track_hold.json'));R=[]
def ab(v):
 c=0
 for r in v:
  c=0 if r['fresh'] or r['reason']=='cropped' else c+1
  if c>2:return True
 return False
for mo in(0,1,None):
 for m in('old','new'):
  L=[v for v in H if v[0]['m']==m and mo in(None,v[0]['mode'])];A=[ab(v) for v in L];e=[v[-1]['e'] if v[-1]['ok'] else 9e9 for v in L]
  d=dict(mode=mo,m=m,n=len(L),stop=sum(A),stop_bad=sum(a and x>50 for a,x in zip(A,e)),silent=sum(not a and x>50 for a,x in zip(A,e)),le5=sum(not a and x<=5 for a,x in zip(A,e)),stop_good=sum(a and x<=10 for a,x in zip(A,e)));R.append(d);print(d)
X=json.load(open('real.json'));X['track']['stop']=[r for r in R if r['mode'] is None];json.dump(X,open('real.json','w'),ensure_ascii=False,separators=(',',':'),allow_nan=False)

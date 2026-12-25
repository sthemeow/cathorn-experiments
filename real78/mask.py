from geo import *
def f(a):
 s,k=a;out=[]
 G={o:ref(s,k,o) for o in O};U=[np.any([G[o][i] for o in O],0) for i in(0,1)]
 for sc in('g35','b60'):
  M=masks(s,k,'glass',sc)
  for i,e in enumerate('LR'):
   ex=sum((m&U[i]).sum()<.5*m.sum() for m in M[i])
   for o in O:
    v=[iou(m,G[o][i]) for m in M[i]];out.append(dict(s=s,k=k,eye=e,o=o,src=sc,vis=bool(T[s,k][o][e]['vis']),iou=max(v,default=0.),n=len(M[i]),extra=int(ex)))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(20) as x:json.dump([r for l in x.map(f,[(s,k) for s in S for k in range(150)]) for r in l],open('g/mask.json','w'))

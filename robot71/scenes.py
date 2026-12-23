import numpy as np
TARGETS=['beaker2','conical_bottle01','conical_bottle02','graduated_cylinder_03']
ALL=TARGETS+['beaker1','conical_bottle03']
def make(split,n,base):
 out=[]
 for i in range(n):
  g=np.random.default_rng(base+i);t=TARGETS[i%4]
  ds=[o for o in ALL if o!=t];g.shuffle(ds)
  xy=[np.array([g.uniform(200,300),g.uniform(-60,40)])]
  for s in g.permutation([-1,1]):xy.append(xy[0]+[s*g.uniform(135,175),g.uniform(-30,110)])
  # start pose: around the bench front; aim error and roll are deliberately not zero
  az=np.radians(90+g.uniform(-35,35));el=-g.uniform(10,30);d=g.uniform(550,800)
  f=np.array([np.cos(np.radians(el))*np.cos(az),np.cos(np.radians(el))*np.sin(az),np.sin(np.radians(el))])
  P=np.r_[xy[0],772.76+60]-d*f
  out.append(dict(id=f'{split}{i:02}',seed=int(base+i),target=t,objects=[t]+ds[:2],xy=[list(map(float,q)) for q in xy],
   P=P.tolist(),pry=[float(el+g.uniform(-5,5)),float(g.uniform(-5,5)),float(np.degrees(az)+g.uniform(-6,6))]))
 return out

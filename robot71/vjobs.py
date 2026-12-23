import json,sys,os,numpy as np
from cam import *
from scipy.spatial.transform import Rotation as Q
M=sys.argv[1];A=[r for r in json.load(open('main/result.json')) if r['method']==M];os.makedirs('video/'+M,exist_ok=True);J=[]
for r in A:
 s=r['s'];n=len(r['track'])
 for f in r['track']:J.append(dict(scene=s,P=f['P'],pry=f['pry'],out=f'video/{M}/{s["id"]}_{f["k"]:02}',src=f['img'],seed=s['seed']+f['k']*1000,k=f['k'],n=n,eyes=False,dist=f['dist'],est=f['est'],err=f.get('err'),blind=False))
 P0=np.array(r['track'][-1]['P']);R0=rot(r['track'][-1]['pry']);g=np.array(r['final']['g']);R1=look(np.array(r['a']));v=Q.from_matrix(R1@R0.T).as_rotvec();m=int(np.ceil(np.linalg.norm(g-P0)/50))
 for i in range(1,m+1):
  P=P0+(g-P0)*i/m;R=Q.from_rotvec(v*i/m).as_matrix()@R0
  J.append(dict(scene=s,P=P.tolist(),pry=pry(R).tolist(),out=f'video/{M}/{s["id"]}_{n+i-1:02}',src=None,seed=s['seed']+(n+i)*1000,k=n+i-1,n=n,eyes=True,dist=float(np.linalg.norm(P-(g-0))),est=r['final'],err=r['err'],blind=True,last=i==m))
json.dump(J,open('video/'+M+'.json','w'));print(len(J),sum(j['blind'] for j in J))

"""Calibration-error runs: camera is offset from where the robot believes it is; the tool itself follows the believed pose + 0.5 mm random.
The first version also added the camera offset to the tool, which cancelled most of the translation error."""
import json,numpy as np,est
from cam import *
A=json.load(open('noise/result.json'))
for r in A:
 if r['end']!='grasp':continue
 s=r['s'];_,h,d=est.CAD[s['target']];g=np.r_[s['xy'][0],772.9606+.35*h];rng=np.random.default_rng(s['seed']+500)
 k=np.array(r['final']['g'])+rng.normal(0,.5/np.sqrt(3),3)-g;R=look(np.array(r['a']))
 r.update(err=float(np.linalg.norm(k)),lat=float(k@R[:,0]),along=float(k@R[:,2]),height=float(k[2]))
import os;os.makedirs('noisefix',exist_ok=True);json.dump(A,open('noisefix/result.json','w'))

"""Third-person view of the point robot. Fixed camera beside the bench; the robot marker exists only in this view."""
import numpy as np
TW,TH,TF=960,576,760.
def cam(scene):
 """fixed per scene: stand to the side of the start->target line, looking down on both"""
 p=np.array(scene['P']);t=np.r_[scene['xy'][0],850.];m=.42*p+.58*t;d=t[:2]-p[:2];d/=np.linalg.norm(d);s=np.array([d[1],-d[0]])
 if s[0]<0:s=-s   # always from the +x side so the back wall stays behind
 o=np.r_[m[:2]+s*820-d*430,1430.];return o,m
def basis(o,m):
 f=(m-o)/np.linalg.norm(m-o);r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);return np.c_[r,np.cross(f,r),f]
def proj(X,scene):
 o,m=cam(scene);q=(np.atleast_2d(X)-o)@basis(o,m);return q[:,:2]*(TF/np.maximum(q[:,2:],1))+[(TW-1)/2,(TH-1)/2]

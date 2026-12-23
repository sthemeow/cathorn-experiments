"""State = xyz (mm, world Z up) + pitch/roll/yaw (deg). Camera midpoint and tool point coincide."""
import numpy as np
W,H,F,B=1280,768,800.,80.
C=np.array([(W-1)/2,(H-1)/2])
def rot(pry):
 p,r,y=np.radians(pry)
 f=np.array([np.cos(p)*np.cos(y),np.cos(p)*np.sin(y),np.sin(p)])
 rt=np.array([np.sin(y),-np.cos(y),0]);dn=np.cross(f,rt)
 return np.c_[np.cos(r)*rt+np.sin(r)*dn,-np.sin(r)*rt+np.cos(r)*dn,f]   # right, down, forward
def pry(R):
 f=R[:,2];y=np.arctan2(f[1],f[0]);p=np.arcsin(np.clip(f[2],-1,1))
 R0=rot([np.degrees(p),0,np.degrees(y)]);r=np.arctan2(R[:,0]@R0[:,1],R[:,0]@R0[:,0])
 return np.degrees([p,r,y])
def look(d,roll=0.):
 d=d/np.linalg.norm(d);return rot([np.degrees(np.arcsin(d[2])),roll,np.degrees(np.arctan2(d[1],d[0]))])
def eyes(P,R):return [P-B/2*R[:,0],P+B/2*R[:,0]]
def project(X,P,R,i):
 q=(np.atleast_2d(X)-eyes(P,R)[i])@R;return q[:,:2]*(F/q[:,2:])+C,q[:,2]

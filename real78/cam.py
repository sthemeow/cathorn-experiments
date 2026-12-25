"""TTD Bumblebee camera (mm), same interface as sim76/cam.py."""
import importlib.util,numpy as np
_s=importlib.util.spec_from_file_location('simcam',__file__.replace('real78','sim76'));_m=importlib.util.module_from_spec(_s);_s.loader.exec_module(_m)
W,H,F,B=1024,768,808.41722915995615,117.341
C=np.array([614.67246246337891,399.34325027465820])
rot,pry,look=_m.rot,_m.pry,_m.look
def eyes(P,R):return [P-B/2*R[:,0],P+B/2*R[:,0]]
def project(X,P,R,i):
 q=(np.atleast_2d(X)-eyes(P,R)[i])@R;return q[:,:2]*(F/q[:,2:])+C,q[:,2]

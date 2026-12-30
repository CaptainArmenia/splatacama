"""rays.py <version> "<view>" W H x,y ... : where the lines of sight meet the painted ground, and how far off the splats are there"""
import sys; sys.path[:0]=['tools/cliff_photos','tools']; import numpy as np, visitor
from near_middle import painted; from tilelib import aim
V=sys.argv[1]; Zf=painted('env2/app','pirca2-05_land_'+V); g=visitor.load('pirca2-05-c3',f'env2/app/pirca2-05_land_{V}.splat'); E_=g['enu']; op=g['opacity']; i=2
while i<len(sys.argv):
    v=sys.argv[i]; W,H=int(sys.argv[i+1]),int(sys.argv[i+2]); i+=3; a,b=[np.array([float(q) for q in t.split(',')]) for t in v.strip().split('>')]; R=aim(a,to=b); f=H/2/np.tan(np.radians(25)); x=(E_-a)@R.T; k=np.flatnonzero(x[:,2]>2); u_,v_=x[k,0]/x[k,2]*f+W/2,x[k,1]/x[k,2]*f+H/2; print(v)
    while i<len(sys.argv) and '>' not in sys.argv[i]:
        p=[float(q) for q in sys.argv[i].split(',')]; i+=1; d=R.T@np.array([(p[0]-W/2)/f,(p[1]-H/2)/f,1.]); d/=np.linalg.norm(d); t=np.concatenate([np.arange(3,150,.1),np.arange(150,900,.3)]); P=a+t[:,None]*d; z=Zf(P[:,0],P[:,1]); h=np.nonzero(P[:,2]<z)[0]; m=(np.abs(u_-p[0])<2.5)&(np.abs(v_-p[1])<2.5)&(op[k]>.3); dd=np.sort(np.linalg.norm(E_[k[m]]-a,axis=1))
        print('  ',p,'ground at',(P[h[0]].round(1).tolist(),round(float(t[h[0]]),1)) if len(h) else None,'splats at',dd[:3].round(1).tolist(),'...',dd[-2:].round(1).tolist())

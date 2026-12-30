"""hit.py <scene> <land version> "<e,n,u>e,n,u" x,y [x,y ...]   where the line of sight of a pixel of a 1600 x 900 page picture meets the painted ground"""
import sys, numpy as np; sys.path.insert(0,'tools'); import visitor
from shore_lib import Land, Shore
s,v,c=sys.argv[1:4]; site=visitor.site(s); L=Land('env2/app',f'{site}_land_{v}'); E=Shore(s)
A,T=[np.array([float(x) for x in p.split(',')]) for p in c.strip().split('>')]; f=T-A; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1]); r/=np.linalg.norm(r); u=np.cross(r,f); k=450/np.tan(np.radians(25))
for p in sys.argv[4:]:
    x,y=[float(q) for q in p.split(',')]; d=f*k+r*(x-800)-u*(y-450); d/=np.linalg.norm(d); t=np.geomspace(3,3000,20000); q=A+d*t[:,None]; R=np.hypot(q[:,0],q[:,1]); C=(np.arctan2(q[:,0],q[:,1])/2/np.pi%1)*L.cols; c0=C.astype(int)%L.cols; z=np.array([np.interp(a,L.R[:,b],L.Z[:,b]) for a,b in zip(R,c0)]); i=np.flatnonzero(q[:,2]<z)
    if len(i): i=i[0]; print(p,'->',q[i].round(1),'distance',round(t[i],1),'from the middle',R[i].round(1),'over the sea',round(q[i,2]-E.sea-q[i,0]*E.lean[0]-q[i,1]*E.lean[1],1))
    else: print(p,'-> sky')

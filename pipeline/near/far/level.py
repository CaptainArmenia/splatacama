"""level.py <scene>   where the water really lies in the photos: heights over the assumed sea of what several photos agree on, by the colour of the pixel (white-teal water against rock)"""
import sys; sys.path.insert(0,'tools'); import numpy as np, os
s=sys.argv[1]; D=f'env2/{s}'; z=np.load(f'{D}/points.npz'); S=np.load(f'{D}/surface.npz'); sea,lean=float(S['sea']),S['lean'].astype(float); p=z['xyz']; v=z['views']; c=z['rgb'].astype(int); d=np.hypot(p[:,0],p[:,1]); h=p[:,2]-sea-p[:,:2]@lean
m=(d>30)&(d<220)&(np.abs(h)<6)&(z['dist']<200); print(s,'points',m.sum(),'views',np.percentile(v[m],[5,50,95]))
b=np.arange(-4,4.01,.25); L=c@np.array([.3,.59,.11]); teal=(c[:,2]-c[:,0]>18); white=(L>190)&(np.abs(c[:,2]-c[:,0])<25); dark=(L<90)&~teal
for n,q in (('teal',teal),('white',white),('dark',dark)):
    k=np.histogram(h[m&q&(v>=3)],b)[0]; print(f'{n:6s}',' '.join(f'{x:5d}' if x<1e5 else f'{x//1000:4d}k' for x in k))
print('       ',' '.join(f'{x:5.2f}' for x in b[:-1]))

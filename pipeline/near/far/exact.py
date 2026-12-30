"""exact.py <scene> <points.npz>   how far the depths of single photos are from the surface that many photos agreed on, by distance: what a photo may differ before it can deny a point"""
import sys; sys.path.insert(0,'tools'); import numpy as np; from concurrent.futures import ThreadPoolExecutor; from shore_lib import Shore
E=Shore(sys.argv[1]); z=np.load(sys.argv[2]); m=(z['v']>=4) if 'v' in z.files else np.ones(len(z['p']),bool); p=z['p'][m].astype(float); p=p[np.random.default_rng(0).permutation(len(p))[:60000]]; ids=E.have[::3]; Z=E.depths(ids)
def one(i):
    x=(p-E.C[i])@E.R[i].T; j=np.flatnonzero(x[:,2]>3); u,v=(x[j,0]/x[j,2]*E.F+E.W/2).astype(int),(x[j,1]/x[j,2]*E.F+E.H/2).astype(int); k=(u>=2)&(v>=2)&(u<E.W-2)&(v<E.H-2); j,u,v=j[k],u[k],v[k]; d=Z[i][v,u]; k=(d>0)&(E.mask(i)[v,u]==0); return x[j[k],2],d[k]-x[j[k],2]
with ThreadPoolExecutor(6) as ex: L=list(ex.map(one,ids))
t=np.concatenate([a for a,_ in L]); e=np.concatenate([b for _,b in L])
for lo,hi in ((10,20),(20,30),(30,40),(40,55),(55,75),(75,100),(100,150),(150,250)):
    q=(t>=lo)&(t<hi)&(np.abs(e)<.12*t); r=e[q]/t[q]*100
    if q.sum()>200: print(f'{lo:3d}-{hi:3d} m  {q.sum():7,}  off by, in %: median {np.median(r):+.2f}, middle 80% {np.percentile(r,10):+.2f} to {np.percentile(r,90):+.2f}; more than 1.5% past {np.mean(r>1.5):.1%}, 2% {np.mean(r>2):.1%}, 3% {np.mean(r>3):.1%}, 4% {np.mean(r>4):.1%}')

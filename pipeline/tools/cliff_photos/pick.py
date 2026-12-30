"""pick.py <joined.splat> <points.npz> "e,n,u>e,n,u" f w h x,y ...   which splats make a pixel: tag (0 old, 1 new, 2 mirrored), source of the nearest point, share, size, colour, distance"""
import sys; sys.path[:0]=['tools/cliff_photos','tools']; import numpy as np, visitor; from tilelib import aim; from scipy.spatial import cKDTree
sp,pf,v=sys.argv[1:4]; f,w,h=float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); a,b=[np.array([float(q) for q in t.split(',')]) for t in v.strip().split('>')]; R=aim(a,to=b); g=visitor.load('pirca2-05-c3',sp); tag=np.load(sp.replace('.splat','_tag.npy')); z=np.load(pf); t=cKDTree(z['p']); x=(g['enu']-a)@R.T; c6=g['cov6']; C=np.zeros((len(x),3,3))
for k,(i,j) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): C[:,i,j]=C[:,j,i]=c6[:,k]
f0=np.flatnonzero(x[:,2]>1)
for q in sys.argv[7:]:
    u,t_=[float(e) for e in q.split(',')]; uu,vv=x[f0,0]/x[f0,2]*f+w/2,x[f0,1]/x[f0,2]*f+h/2; k=f0[(np.abs(uu-u)<60)&(np.abs(vv-t_)<60)]; X=x[k]; J=np.zeros((len(k),2,3)); J[:,0,0]=f/X[:,2]; J[:,0,2]=-f*X[:,0]/X[:,2]**2; J[:,1,1]=f/X[:,2]; J[:,1,2]=-f*X[:,1]/X[:,2]**2; Cc=R@C[k]@R.T; S2=J@Cc@J.transpose(0,2,1)+np.eye(2)*.3; d=np.c_[u-(X[:,0]/X[:,2]*f+w/2),t_-(X[:,1]/X[:,2]*f+h/2)]; m=np.einsum('ni,nij,nj->n',d,np.linalg.inv(S2),d); al=g['opacity'][k]*np.exp(-.5*m); o=np.argsort(X[:,2]); T=1.; print('pixel',q)
    n=0
    for i in o:
        if m[i]>9 or al[i]*T<.04: T*=1-(al[i] if m[i]<=9 else 0); continue
        dd,jj=t.query(g['enu'][k[i]]); print(f"  tag {tag[k[i]]} src {z['src'][jj]} ({dd:.2f} m) share {al[i]*T:.2f} at {np.linalg.norm(X[i]):.0f} m {g['enu'][k[i]].round(1).tolist()} size {np.sort(g['sig'][k[i]])[::-1].round(2).tolist()} rgb {g['rgb'][k[i]].astype(int).tolist()}"); T*=1-al[i]; n+=1
        if T<.05 or n>7: break
    print('  rest',round(T,2))

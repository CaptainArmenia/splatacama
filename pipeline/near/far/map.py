"""map.py <scene> <points.npz> <live.splat> <out.jpg> [reach]   seen from above: the measured shore points (colour, height over the sea), and the live scene's splats (colour, and how many a square metre)"""
import sys,os,json; sys.path.insert(0,'tools'); import numpy as np, cv2
from shore_lib import Shore
scene,pts,live,out=sys.argv[1:5]; RE=float(sys.argv[5]) if len(sys.argv)>5 else 150.; E=Shore(scene); z=np.load(pts); p=z['p']; k=z['k']; N=1000; q=2*RE/N
import visitor
L=visitor.load(scene,live); e,rgb,al=L['enu'],L['rgb'],L['opacity']
def grid(P,V,red):
    x=((P[:,0]+RE)/q).astype(int); y=((RE-P[:,1])/q).astype(int); ok=(x>=0)&(y>=0)&(x<N)&(y<N); i=y[ok]*N+x[ok]; o=np.argsort(P[ok,2]); g=np.full((N*N,)+V.shape[1:],np.nan,np.float32)
    g[i[o]]=V[ok][o]; return g.reshape((N,N)+V.shape[1:]),np.bincount(i,minlength=N*N).reshape(N,N)
c,n=grid(p,k,0); h,_=grid(p,E.over(p)[:,None],0); lc,ln=grid(e[al>.3],rgb[al>.3],0)
bg=lambda g,v: np.where(np.isnan(g),v,g)
A=bg(c,235)[...,::-1].astype(np.uint8); Hh=cv2.applyColorMap((bg(h[...,0],0).clip(0,20)/20*255).astype(np.uint8),cv2.COLORMAP_TURBO); Hh[np.isnan(h[...,0])]=235; B=bg(lc,235)[...,::-1].astype(np.uint8); D=cv2.applyColorMap((np.log2(1+ln/q/q)/10*255).clip(0,255).astype(np.uint8),cv2.COLORMAP_TURBO); D[ln==0]=235
for im in (A,Hh,B,D):
    for r in range(20,int(RE),20): cv2.circle(im,(N//2,N//2),int(r/q),(0,0,0) if r%100 else (0,0,255),1)
    for i in range(len(E.C)): cv2.circle(im,(int((E.C[i,0]+RE)/q),int((RE-E.C[i,1])/q)),3,(255,0,255),-1)
cv2.imwrite(out,np.vstack([np.hstack([A,Hh]),np.hstack([B,D])]),[1,88]); print(out)

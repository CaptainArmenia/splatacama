"""steps.py <scene> <old land version> <new land version> "<e0,e1,n0,n1>" <out.jpg> [metres a pixel=.05] ["e,n>e,n" ...]   the painted ground seen from above, coloured by its height over the sea (0 to 6 m) and lit from the side so that steps show: old, new, new with the shore's points (white measured, black splats, pink made up). For each line given: heights along it, old/new"""
import sys, os; sys.path.insert(0,"tools"); import numpy as np, visitor, cv2
from shore_lib import Shore, Land
s, old, new, box, out = sys.argv[1:6]; e0,e1,n0,n1=map(float,box.split(',')); A='env2/app'; site=visitor.site(s); px=float(sys.argv[6]) if len(sys.argv)>6 else .05
E=Shore(s); L0,L1=(Land(A,f'{site}_land_{v}') for v in (old,new)); W=int((e1-e0)/px); H=int((n1-n0)/px); X,Y=np.meshgrid(e0+(np.arange(W)+.5)*px, n1-(np.arange(H)+.5)*px); r=np.hypot(X,Y); t=(np.arctan2(X,Y)/2/np.pi%1)*L0.cols; c0=t.astype(int)%L0.cols; g=t-t.astype(int)
def z(L):
    o=[np.zeros((H,W)),np.zeros((H,W))]
    for k,c in enumerate((c0,(c0+1)%L.cols)):
        for u in np.unique(c): m=c==u; o[k][m]=np.interp(r[m],L.R[:,u],L.Z[:,u])
    return o[0]*(1-g)+o[1]*g
sea=E.sea+X*E.lean[0]+Y*E.lean[1]; Z0,Z1=z(L0)-sea,z(L1)-sea; P=np.load(f'shore/{s}/f.npz'); p=P['p'].astype(float); v=P['v']; W_=np.load(f'shore/{s}/w.npz')['p'].astype(float)
def shade(Z):
    gy,gx=np.gradient(Z,px); sh=np.clip(.75-.35*gx+.35*gy,0,1.3); c=cv2.applyColorMap((np.clip((Z+.5)/6,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO).astype(float); return np.clip(c*sh[...,None],0,255).astype(np.uint8)
a,b=shade(Z0),shade(Z1); c=b.copy()
def dots(im,q,col):
    x=((q[:,0]-e0)/px).astype(int); y=((n1-q[:,1])/px).astype(int); m=(x>=0)&(y>=0)&(x<W)&(y<H); im[y[m],x[m]]=col
    return m
dots(c,W_,(255,255,255)); m=dots(c,p,(0,0,0)); dots(c,p[v==0],(255,0,255)); cv2.imwrite(out,np.hstack([a,b,c])); print('old, new, new with points (white measured, black splats, pink made up); heights over the sea 0-6 m; mean lowering',np.round((Z0-Z1).mean(),2))
def prof(a_,b_,n=24):
    q=np.linspace(0,1,n)[:,None]*(np.array(b_)-a_)+a_; x=((q[:,0]-e0)/px).astype(int).clip(0,W-1); y=((n1-q[:,1])/px).astype(int).clip(0,H-1); print(' '.join(f'{Z0[j,i]:.1f}/{Z1[j,i]:.1f}' for i,j in zip(x,y)))
for l in sys.argv[7:]: a_,b_=[[float(v) for v in w.split(',')] for w in l.strip().split('>')]; print(l); prof(a_,b_)

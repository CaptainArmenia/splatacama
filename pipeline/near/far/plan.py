"""plan.py <scene> <out.jpg> <e0,n0,e1,n1> <points.npz> ...   measured points from above, highest on top, one panel a file (filled ones orange), a line every 5 m; last panel: how many photos measured each half metre at all (stereo_full, before any agreement), white none"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2; from shore_lib import Shore
s,out,box,*F=sys.argv[1:]; e0,n0,e1,n1=map(float,box.split(',')); k=16; W,H=int((e1-e0)*k),int((n1-n0)*k); R=[]
def grid(im):
    for e in range(int(np.ceil(e0/5))*5,int(e1)+1,5): cv2.line(im,(int((e-e0)*k),0),(int((e-e0)*k),H),(90,90,255) if e%10==0 else (190,190,255),1); cv2.putText(im,str(e),(int((e-e0)*k)+2,12),0,.4,(0,0,200),1)
    for n in range(int(np.ceil(n0/5))*5,int(n1)+1,5): cv2.line(im,(0,int((n1-n)*k)),(W,int((n1-n)*k)),(90,90,255) if n%10==0 else (190,190,255),1); cv2.putText(im,str(n),(2,int((n1-n)*k)-2),0,.4,(0,0,200),1)
    return im
for f in F:
    z=np.load(f); p=z['p']; firm=z['firm'] if 'firm' in z.files else np.ones(len(p),bool); m=(p[:,0]>e0)&(p[:,0]<e1)&(p[:,1]>n0)&(p[:,1]<n1); o=np.flatnonzero(m); o=o[np.argsort(p[o,2])]; im=np.full((H,W,3),255,np.uint8)
    x,y=((p[o,0]-e0)*k).astype(int).clip(1,W-2),((n1-p[o,1])*k).astype(int).clip(1,H-2); c=np.where(firm[o][:,None],z['k'][o][:,::-1],np.array([0,120,255])).astype(np.uint8)
    for dy in (-1,0,1):
        for dx in (-1,0,1): im[y+dy,x+dx]=c
    R.append(grid(im))
E=Shore(s); hh=[]; g=.5; nx,ny=int((e1-e0)/g),int((n1-n0)/g); C=np.zeros((ny,nx),int)
from concurrent.futures import ThreadPoolExecutor
def one(i):
    d=np.load(f"{E.D}/stereo_full/{E.names[i]}.npz")["depth"][::3,::3].astype(np.float32); q=(np.stack([E.X[::3,::3]*d,E.Y[::3,::3]*d,d],-1)[d>0]).astype(np.float32)@E.R[i].astype(np.float32)+E.C[i]; m=(q[:,0]>e0)&(q[:,0]<e1)&(q[:,1]>n0)&(q[:,1]<n1); return np.bincount(((q[m,1]-n0)/g).astype(int).clip(0,ny-1)*nx+((q[m,0]-e0)/g).astype(int).clip(0,nx-1),minlength=nx*ny).reshape(ny,nx)>=1
near=[i for i in E.have if np.hypot(E.C[i][0]-(e0+e1)/2,E.C[i][1]-(n0+n1)/2)<70]
with ThreadPoolExecutor(6) as ex: C=sum(c.astype(int) for c in ex.map(one,near))
im=cv2.applyColorMap((np.minimum(C,12)/12*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS); im[C==0]=255; R.append(grid(cv2.resize(im[::-1],(W,H),interpolation=cv2.INTER_NEAREST)))
cv2.imwrite(out,np.hstack([np.hstack([r,np.zeros((H,6,3),np.uint8)]) for r in R]),[1,88]); print(W,H,len(R))

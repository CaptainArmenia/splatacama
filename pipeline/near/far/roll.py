"""roll.py <scene> <out.jpg> <eye height over the sea> <from deg> <to deg> <land version> ...   the painted ground all round as seen from the middle, flat (no relief): bearing across, angle under the horizon down; versions one under the other. DEP=.4,14: from how far to how far under the horizon, in degrees"""
import os, sys, cv2, numpy as np
sys.path.insert(0,os.path.expanduser('~/datasets/pircas-work/tools')); import visitor
from shore_lib import Land
s,out,h,a0,a1=sys.argv[1],sys.argv[2],*map(float,sys.argv[3:6]); A=f"{visitor.WORK}/env2/app"; L_=[]
for v in sys.argv[6:]:
    n=f"{visitor.site(s)}_land_{v}"; L=Land(A,n); T=cv2.imread(f"{A}/{n}_land.webp"); H,W=T.shape[:2]; inn=L.inner; b=np.radians(np.linspace(a0,a1,1700)); dep=np.radians(np.linspace(*(map(float,os.environ.get('DEP','.4,14').split(','))),340)); r=h/np.tan(dep); c=(b/(2*np.pi)%1)*L.cols; row=L.row
    mx=np.broadcast_to(((b/(2*np.pi)%1)*W-.5).astype(np.float32),(340,1700)); my=np.zeros((340,1700),np.float32)
    for x in range(1700): k=int(c[x])%L.cols; my[:,x]=np.interp(r,L.R[inn:,k],row[inn:,k])*H-.5
    im=cv2.remap(T,mx,my,cv2.INTER_AREA if False else cv2.INTER_LINEAR); cv2.putText(im,v,(8,24),0,.8,(255,255,255),2); L_+=[im,np.full((6,1700,3),255,np.uint8)]
cv2.imwrite(out,np.vstack(L_),[1,92])

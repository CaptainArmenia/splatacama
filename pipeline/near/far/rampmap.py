"""rampmap.py <scene> <land old> <land new> <out.jpg> [half]   where the new sheet stands higher than the old one: from above, 0.25 m a dot; grey = height over the sea, red-yellow = raised by 0-2 m, blue = lowered"""
import sys; sys.path.insert(0,'tools'); import numpy as np, visitor, cv2
from shore_lib import Shore, Land
s,a,b,out=sys.argv[1:5]; H=float(sys.argv[5]) if len(sys.argv)>5 else 110; px=.2; E=Shore(s); L=[Land('env2/app',f'{visitor.site(s)}_land_{v}') for v in (a,b)]
n=int(2*H/px); g=(np.arange(n)+.5)*px-H; X,Y=np.meshgrid(g,-g); r=np.hypot(X,Y); th=np.arctan2(X,Y)/2/np.pi%1; o=[]
for l in L:
    j=(th*l.cols).astype(int)%l.cols; z=np.zeros(X.shape)
    for c in np.unique(j): k=j==c; z[k]=np.interp(r[k],l.R[:,c],l.Z[:,c])
    o.append(z-E.sea-X*E.lean[0]-Y*E.lean[1])
u,v=o; d=v-u; im=np.repeat((np.clip(v/8,0,1)*200+40)[...,None],3,2).astype(np.uint8); im[v<.05]=(120,70,30)
k=d>.05; im[k]=np.stack([np.zeros(k.sum()),np.clip(d[k]/2,0,1)*255,np.full(k.sum(),255)],1); k=d<-.05; im[k]=np.stack([np.full(k.sum(),255),np.clip(1+d[k]/2,0,1)*200,np.zeros(k.sum())],1)
for q in range(20,int(H),20): cv2.circle(im,(n//2,n//2),int(q/px),(90,90,90),1)
cv2.imwrite(out,im,[1,90]); print('raised',(d>.05).sum()*px*px,'m2, lowered',(d<-.05).sum()*px*px)

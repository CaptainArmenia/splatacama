"""patch.py <scene> <out.jpg> <e,n> <half> <px> <land> ...   the painted ground round a place, from above, as the app colours it (own picture beyond 18 m, the middle one inside), and its height over the sea; one row for each land version"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2, visitor, json
from shore_lib import Shore, Land
s,out,at,half,px,*V=sys.argv[1:]; e0,n0=(float(v) for v in at.split(',')); half=float(half); px=float(px); E=Shore(s); site=visitor.site(s); n=int(2*half/px); g=(np.arange(n)+.5)*px-half; X,Y=np.meshgrid(g+e0,-g+n0); r=np.hypot(X,Y); th=np.arctan2(X,Y)/2/np.pi%1; o=[]
for v in V:
    l=Land('env2/app',f'{site}_land_{v}'); tex=cv2.imread(f'env2/app/{site}_land_{v}_land.webp'); H,W=tex.shape[:2]; j=(th*l.cols).astype(int)%l.cols; z=np.zeros(X.shape); row=np.zeros(X.shape); wet=np.zeros(X.shape)
    for c in np.unique(j): k=j==c; z[k]=np.interp(r[k],l.R[:,c],l.Z[:,c]); row[k]=np.interp(r[k],l.R[:,c],l.row[:,c]); wet[k]=np.interp(r[k],l.R[:,c],l.wet[:,c])
    z=z-E.sea-X*E.lean[0]-Y*E.lean[1]; p=cv2.remap(tex,(th*W-.5).astype(np.float32),(row*H-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    h=np.repeat((np.clip(z/4,0,1)*215+30)[...,None],3,2).astype(np.uint8); h[(wet>.5)]=(150,90,30); h[(z<.05)&(wet<=.5)]=(0,120,220)
    for q in (18,24,30): cv2.circle(h,(int((0-e0+half)/px),int((n0+half)/px)),int(q/px),(80,255,80),1)
    o.append(np.hstack([p,h])); print(v,'ring heights at the middle of the patch:',[(round(float(l.R[k,int((np.arctan2(e0,n0)/2/np.pi%1)*l.cols)]),1),round(float(l.Z[k,int((np.arctan2(e0,n0)/2/np.pi%1)*l.cols)]-E.sea-e0*E.lean[0]-n0*E.lean[1]),2),bool(l.wet[k,int((np.arctan2(e0,n0)/2/np.pi%1)*l.cols)])) for k in range(l.rows) if 17<l.R[k,int((np.arctan2(e0,n0)/2/np.pi%1)*l.cols)]<33])
im=np.vstack(o); f=max(1,int(700/n)); cv2.imwrite(out,cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_NEAREST),[1,92]); print(im.shape,f)

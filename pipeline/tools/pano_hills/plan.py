# the painted ground and the splats of a scene from straight above, side by side. plan.py <scene> <site> <version> <out.jpg> x0 x1 y0 y1 px
import sys; sys.path[:0]=['tools','tools/pano_hills']; import numpy as np, cv2, visitor
from shore_lib import Land
import importlib; top=importlib.import_module('top')
sc,site,ver,out=sys.argv[1:5]; x0,x1,y0,y1,px=(float(v) for v in sys.argv[5:10]); A='env2/app'
L=Land(A,f'{site}_land_{ver}'); inn=L.inner; print('mesh',L.R.shape,'inner',inn,'radius',L.R[0,0].round(1),L.R[-1,0].round(0))
W,H=int((x1-x0)/px),int((y1-y0)/px); X,Y=np.meshgrid(x0+(np.arange(W)+.5)*px,y1-(np.arange(H)+.5)*px); R=np.hypot(X,Y); B=(np.arctan2(X,Y)%(2*np.pi))/(2*np.pi)
def plan(tag):
    T=cv2.imread(f'{A}/{site}_land_{ver}_{tag}.webp').astype(np.float32); h,w=T.shape[:2]; c=(np.arange(w)+.5)/w*L.cols; c0=c.astype(int)%L.cols; v=np.zeros((H,W),np.float32); cc=(B*w-.5); ci=np.round(cc).astype(int)%w; order=np.argsort(ci.ravel(),kind='stable'); cs=ci.ravel()[order]; b=np.flatnonzero(np.r_[True,cs[1:]!=cs[:-1],True]); vf=np.zeros(H*W,np.float32); Rf=R.ravel()
    for i in range(len(b)-1): q=order[b[i]:b[i+1]]; k=c0[cs[b[i]]]; vf[q]=np.interp(Rf[q],L.R[inn:,k],L.row[inn:,k])*h-.5
    return cv2.remap(np.concatenate([T,T[:,:2]],1),(cc%w).astype(np.float32),vf.reshape(H,W),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
a=plan('above'); l=plan('land'); g=visitor.load(sc,f'{A}/{site}_land_{ver}.splat'); im,al,z=top.above(g,None,x0,x1,y0,y1,px); s=im[...,::-1]*al[...,None]+a*(1-al[...,None]); o=[a,l,s]
for q in o:
    for r in (25,50,100,150,200): cv2.circle(q,(int(-x0/px),int(y1/px)),int(r/px),(0,0,255),1)
cv2.imwrite(out,np.hstack([q.clip(0,255).astype(np.uint8) for q in o]),[1,90]); np.savez(out.replace('.jpg','.npz'),above=a.clip(0,255).astype(np.uint8),land=l.clip(0,255).astype(np.uint8),al=(al*255).astype(np.uint8),z=z.astype(np.float32),im=im.clip(0,255).astype(np.uint8)); print('ok')

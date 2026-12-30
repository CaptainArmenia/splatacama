"""deep.py <scene> <out.jpg> <photo> <photo> ... [BOX=e0,n0,e1,n1 FROM=near_a]   photos beside their measured depth (stereo_full) drawn as a lit surface; red outline: the pixels that fall in the box on the plan"""
import sys, os; sys.path.insert(0,'tools'); import numpy as np, cv2; from shore_lib import Shore
s,out,*P=sys.argv[1:]; E=Shore(s); R=[]; box=[float(v) for v in os.environ['BOX'].split(',')] if os.environ.get('BOX') else None
for q in P:
    i=next(k for k,n in enumerate(E.names) if q in n); d=np.load(f"{E.D}/{os.environ.get('FROM','stereo_full')}/{E.names[i]}.npz")["depth"].astype(np.float32); im=E.photo(i).astype(np.uint8); X=(np.stack([E.X*d,E.Y*d,d],-1))@E.R[i]+E.C[i]; gx,gy=np.gradient(X,axis=1),np.gradient(X,axis=0); n=np.cross(gx,gy); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; n*=np.sign(((E.C[i]-X)*n).sum(-1,keepdims=True)); L=np.array([.4,-.4,.82]); g=(np.clip(n@L,0,1)*230+20)*(d>0); g=np.repeat(g[...,None],3,2).astype(np.uint8)
    if box: m=((X[...,0]>box[0])&(X[...,0]<box[2])&(X[...,1]>box[1])&(X[...,1]<box[3])&(d>0)).astype(np.uint8); c,_=cv2.findContours(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); [cv2.drawContours(v,c,-1,(0,0,255),2) for v in (im,g)]
    row=np.hstack([im,g]); cv2.putText(row,E.names[i],(12,40),0,1.1,(0,0,255),3); R.append(cv2.resize(row,(1800,int(1800*row.shape[0]/row.shape[1])),interpolation=cv2.INTER_AREA))
cv2.imwrite(out,np.vstack(R),[1,88])

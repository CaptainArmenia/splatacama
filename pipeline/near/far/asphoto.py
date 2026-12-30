"""asphoto.py <scene> <photo's four digits> <u0,v0,u1,v1 in the photo> <out.jpg> <file.splat> ...   a piece of a photo, and the same piece drawn from each splat file as that photo's camera sees it (undistorted)"""
import sys, os; sys.path.insert(0,'tools'); import numpy as np, cv2, visitor
s,n,b,out,*F=sys.argv[1:]; c=np.load(f'env2/{s}/cameras.npz',allow_pickle=True); i=[k for k,q in enumerate(c['names']) if str(q)[4:8]==n][0]; R,C=c['R'][i].astype(float),c['C'][i].astype(float); fx,fy,ox,oy,k1,k2,p1,p2=c['orig'][i]; u0,v0,u1,v1=(float(x) for x in b.split(',')); W,H=int(u1-u0),int(v1-v0); k=min(1,1400/W); w,h=int(W*k),int(H*k)
im=cv2.imread(os.path.join(str(c['photos']),str(c['names'][i]))); X,Y=np.meshgrid(((np.arange(w)+.5)/k+u0-ox)/fx,((np.arange(h)+.5)/k+v0-oy)/fy); r2=X*X+Y*Y; rad=1+k1*r2+k2*r2*r2; U=fx*(X*rad+2*p1*X*Y+p2*(r2+2*X*X))+ox; V=fy*(Y*rad+p1*(r2+2*Y*Y)+2*p2*X*Y)+oy
A=[cv2.remap(im,(U-.5).astype(np.float32),(V-.5).astype(np.float32),cv2.INTER_AREA if False else cv2.INTER_LINEAR,borderValue=(255,0,255))]
for f in F:
    g=visitor.load(s,f); e=g['enu']; q=(e-C)@R.T; keep=q[:,2]>1; m,T,*_=visitor.draw(e,g['cov6'],g['opacity'],g['rgb'],keep,R,np.ascontiguousarray(-R@C),fx*k,(ox-u0)*k,(oy-v0)*k,w,h,.3,0.); m=np.asarray(m,float); m=m if m.max()>2 else m*255; sky=np.array([235,190,120.])[None,None]; o=m[...,::-1]+np.asarray(T)[...,None]*sky if True else m; A.append(np.clip(o,0,255).astype(np.uint8))
cv2.imwrite(out,np.vstack(A),[1,93]); print(A[0].shape,len(A))

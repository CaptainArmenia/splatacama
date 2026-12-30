"""duo.py <live.jpg> <new.jpg> <out.jpg> [1,2,4] [cols=2 rows=3]   pairs from two sheets of views.sh: live on the left, new on the right, one row per view"""
import sys, cv2, numpy as np
a,b,out=(sys.argv[1:4]); K=[int(k)-1 for k in sys.argv[4].split(',')] if len(sys.argv)>4 else None; A,B=cv2.imread(a),cv2.imread(b); cols=2; w=A.shape[1]//cols; h=round(w*9/16); n=round(A.shape[0]/h)*cols; R=[]
def label(im,t): im=im.copy(); cv2.rectangle(im,(0,0),(20+len(t)*15,34),(0,0,0),-1); cv2.putText(im,t,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2,cv2.LINE_AA); return im
hs=A.shape[0]/(n//cols)
for k in (K if K is not None else range(n)):
    y,x=k//cols,k%cols; c=lambda M: M[int(y*M.shape[0]/(n//cols)):int((y+1)*M.shape[0]/(n//cols)), x*M.shape[1]//cols:(x+1)*M.shape[1]//cols]; u,v=c(A),c(B); v=cv2.resize(v,(u.shape[1],u.shape[0])); R.append(np.hstack([label(u,'Live'),np.full((u.shape[0],8,3),255,np.uint8),label(v,'New')]))
cv2.imwrite(out,np.vstack([np.vstack([r,np.full((8,r.shape[1],3),255,np.uint8)]) for r in R]),[1,90]); print(out, np.vstack(R).shape)

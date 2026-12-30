"""pairs.py <out.jpg> <a.png> <b.png> <n views> [share of the height from the top]   two sheets of the same n views, one under the other in each (lookp.sh with COLS=1): the first left, the second right"""
import sys,cv2,numpy as np
out,a,b,n=sys.argv[1:5]; n=int(n); y1=float(sys.argv[5]) if len(sys.argv)>5 else 1.; A,B=cv2.imread(a),cv2.imread(b); h=A.shape[0]//n; R=[]
for k in range(n): u,v=(M[k*h:k*h+int(h*y1)] for M in (A,B)); R.append(np.hstack([u,np.full((u.shape[0],8,3),255,np.uint8),v])); R.append(np.full((8,R[-1].shape[1],3),255,np.uint8))
o=np.vstack(R); f=2400/o.shape[1]; o=cv2.resize(o,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); cv2.imwrite(out,o,[1,88]); print(o.shape)

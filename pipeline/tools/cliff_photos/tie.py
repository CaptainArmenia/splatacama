"""tie.py <work>   the same spots of the cliff found in several photos, their places worked out from photos whose own places are known, and the 360 photo turned so that it agrees with them"""
import sys, time; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; from scipy.optimize import least_squares; from concurrent.futures import ThreadPoolExecutor
W0=sys.argv[1]; t0=time.time(); cv2.setNumThreads(1); s=Src(W0); N=['o0188','c0011','c0012','c0022','c0023','c0024','c0025','o0182','c0974','c0975','c0976','o0256','c0960','c0961','c0962','c0963','pano']; to=np.array([40,110,7.]); f,w,h=2400.,1936,1440; T={}
def feat(n):
    f_,R0,C,cam=s.L[n]; R=aim(C,to=to if n[0]!='c' or C[2]<15 else np.array([33,75,5.])); im,ok=s.cut(n,dirs(R,f,w,h)); g=cv2.createCLAHE(2.5,(8,8)).apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)); m=cv2.erode(ok.astype(np.uint8),np.ones((15,15)))*255; kp,d=cv2.SIFT_create(6500,contrastThreshold=.012).detectAndCompute(g,m); s.im.pop(n,None); p=np.array([v.pt for v in kp])+.5; d=np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-6)); return n,(R,C,p,d.astype(np.float32),np.array([v.size for v in kp]))
with ThreadPoolExecutor(3) as ex: T=dict(ex.map(feat,N))
print({n:len(T[n][2]) for n in N},round(time.time()-t0),'s')
def ray(n,p,rot=None): R=T[n][0] if rot is None else rot@T[n][0]; d=np.stack([(p[:,0]-w/2)/f,(p[:,1]-h/2)/f,np.ones(len(p))],1)@R; return d/np.linalg.norm(d,axis=1,keepdims=True)
def tri(Ca,a,Cb,b):          # nearest point of two lines; how far apart they pass, as an angle; the angle between them
    n=np.cross(a,b); nn=np.linalg.norm(n,axis=1); B=Cb-Ca; ta=np.einsum('ij,ij->i',np.cross(np.broadcast_to(B,a.shape),b),n)/np.maximum(nn**2,1e-12); tb=np.einsum('ij,ij->i',np.cross(np.broadcast_to(B,a.shape),a),n)/np.maximum(nn**2,1e-12); gap=np.abs(n@B)/np.maximum(nn,1e-9); X=(Ca+a*ta[:,None]+Cb+b*tb[:,None])/2; return X,ta,tb,np.degrees(gap/np.maximum(ta,1)),np.degrees(np.arcsin(np.minimum(nn,1)))
def pair(q):
    a,b=q; A,B=T[a],T[b]; S_=A[3]@B[3].T; j=S_.argmax(1); v=S_[np.arange(len(j)),j]; S2=S_.copy(); S2[np.arange(len(j)),j]=-1; v2=S2.max(1); back=S_.argmax(0); d1,d2=np.sqrt(np.maximum(2-2*v,0)),np.sqrt(np.maximum(2-2*v2,0)); ok=(back[j]==np.arange(len(j)))&(d1<.86*d2); i=np.flatnonzero(ok); j=j[i]; X,ta,tb,gap,ang=tri(A[1],ray(a,A[2][i]),B[1],ray(b,B[2][j])); tol=.35 if 'pano' in q else .12; k=(ta>25)&(ta<260)&(tb>20)&(gap<tol)&(ang>.6); return q,i[k],j[k],X[k],gap[k],ang[k],len(i)
Q=[(N[a],N[b]) for a in range(len(N)) for b in range(a+1,len(N)) if np.linalg.norm(T[N[a]][1]-T[N[b]][1])>1.5]
with ThreadPoolExecutor(3) as ex: M=list(ex.map(pair,Q))
print(round(time.time()-t0),'s; pairs with the most (matches, of them possible, median distance from the 360 photo):'); Cp=T['pano'][1]
for q,i,j,X,gap,ang,n in sorted(M,key=lambda m:-len(m[1]))[:22]: r=np.linalg.norm(X-Cp,axis=1); print(f'  {q[0]}-{q[1]}: {n}, {len(i)}; beyond 85 m {int((r>85).sum())}, median {np.median(r):.0f} m, lines pass within {np.median(gap):.3f} deg')
import pickle; pickle.dump((N,{n:(T[n][0],T[n][1],T[n][2],T[n][4]) for n in N},[(m[0],m[1],m[2],m[3],m[4],m[5]) for m in M],f,w,h),open(W0+'/tie.pkl','wb'))

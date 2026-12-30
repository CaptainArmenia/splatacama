"""turns.py <pieces.npz> <out.npz>   each stitched piece of the 360 photo as a camera of its own: its turn (and place, held near the first guess), from the matches"""
import sys; import numpy as np; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1]); L=z['L']; f=float(z['f']); w,h=[float(v) for v in z['wh']]; R,C=z['R'],z['C']; L=L[L[:,7]>.06]
ray=np.c_[(L[:,0]+.5-w/2)/f,(L[:,1]+.5-h/2)/f,np.ones(len(L))]; X=(ray*L[:,5:6]); ob=np.c_[(L[:,0]+L[:,2]+.5-w/2)/f,(L[:,1]+L[:,3]+.5-h/2)/f,np.ones(len(L))]; ob/=np.linalg.norm(ob,axis=1,keepdims=True); u0=ray/np.linalg.norm(ray,axis=1,keepdims=True)
def two(i):          # turn that carries both
    A,B=u0[i],ob[i]; H=(B.T@A); U,_,V=np.linalg.svd(H); D=np.diag([1,1,np.linalg.det(U@V)]); return U@D@V
def err(T,t=np.zeros(3)): y=(X-t)@T.T; y/=np.linalg.norm(y,axis=1,keepdims=True); return np.linalg.norm(y-ob,axis=1)*f
rng=np.random.default_rng(1); left=np.ones(len(L),bool); out=[]
for k in range(6):
    ix=np.flatnonzero(left); best=None
    if len(ix)<25: break
    for _ in range(4000):
        a=rng.choice(ix); near=ix[(np.abs(L[ix,0]-L[a,0])<500)&(np.abs(L[ix,1]-L[a,1])<300)&(np.abs(L[ix,0]-L[a,0])+np.abs(L[ix,1]-L[a,1])>60)]
        if not len(near): continue
        T=two([a,rng.choice(near)]); e=err(T)[ix]; n=(e<4).sum()
        if best is None or n>best[0]: best=(n,T)
    T,t=best[1],np.zeros(3)
    for it in range(8):
        e=err(T,t); q=left&(e<(6 if it<3 else 3.5))
        def fun(p): y=(X[q]-p[3:])@(Ro.from_rotvec(p[:3]).as_matrix()@T).T; y/=np.linalg.norm(y,axis=1,keepdims=True); return np.r_[((y-ob[q])*f).ravel(),(p[3:])/.15*3]
        s=least_squares(fun,np.r_[np.zeros(3),t],loss='soft_l1',f_scale=1.); T=Ro.from_rotvec(s.x[:3]).as_matrix()@T; t=s.x[3:]
    e=err(T,t); q=left&(e<3.5)
    if q.sum()<25: break
    d=L[q,5]; print(f'piece {k}: {q.sum()} matches, half within {np.median(e[q]):.2f} px (of 42 a degree), nine of ten {np.percentile(e[q],90):.2f}; turn {np.degrees(np.linalg.norm(Ro.from_matrix(T).as_rotvec())):.2f} deg, moved {np.round(t@R,2)} m (e,n,u); x {np.percentile(L[q,0],[2,50,98]).round()}, y {np.percentile(L[q,1],[2,50,98]).round()}, distances {np.percentile(d,[2,50,98]).round()}, photos {len(set(L[q,6]))}'); out.append((T@R,C+t@R,q.sum())); left&=~(e<8)
print('left over',left.sum()); np.savez(sys.argv[2],R=np.array([o[0] for o in out]),C=np.array([o[1] for o in out]),n=np.array([o[2] for o in out]))

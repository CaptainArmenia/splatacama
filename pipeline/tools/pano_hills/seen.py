# what a splat file draws from the panorama's own place, on the straightened panorama's grid (24 a degree): cover, distance, colour
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor, numba as nb, time
S=sys.argv[1]; f,out=sys.argv[2],sys.argv[3]; T=np.load(S+'/true.npz'); C=T['C'].astype(float); ppd=24; e0,e1=-14,22; W,H=360*ppd,(e1-e0)*ppd; t0=time.time(); g=visitor.load('pirca2-09-b',f)
B=[(b,p) for b in np.arange(0,360,40) for p in (3,)]; w,h=1180,1000; F=w/2/math.tan(math.radians(23)); Rs=[]
for b,p in B: Rs.append(visitor.camera(C,C+np.array([math.cos(math.radians(p))*math.sin(math.radians(b)),math.cos(math.radians(p))*math.cos(math.radians(b)),math.sin(math.radians(p))]),w,h)[0])
@nb.njit(parallel=True)
def many(e,c6,o,k,keep,R,t,F,w,h,I,A,D):
    for j in nb.prange(len(R)): i,T_,d,_,_,_=visitor.draw(e,c6,o,k,keep[j],R[j],t[j],F,w/2,h/2,w,h,.3,.01); I[j]=i; A[j]=1-T_; D[j]=d
Rs=np.stack(Rs); ts=np.stack([-R@C for R in Rs]); e=g['enu']; r=np.linalg.norm(e-C,axis=1); keep=np.stack([((e-C)@R[2]>.4*r)&(r>1.5) for R in Rs]); n=len(B); I=np.zeros((n,h,w,3),np.float32); A=np.zeros((n,h,w),np.float32); D=np.zeros((n,h,w),np.float32); nb.set_num_threads(5); many(e,g['cov6'],g['opacity'],g['rgb'],keep,Rs,ts,F,w,h,I,A,D)
bb,ee=np.meshgrid(np.radians((np.arange(W)+.5)/ppd),np.radians(e1-(np.arange(H)+.5)/ppd)); d=np.stack([np.cos(ee)*np.sin(bb),np.cos(ee)*np.cos(bb),np.sin(ee)],-1); OI=np.zeros((H,W,3),np.float32); OA=np.zeros((H,W),np.float32); OD=np.zeros((H,W),np.float32); best=np.zeros((H,W),np.float32)
for j,R in enumerate(Rs):
    q=d@R.T; z=np.maximum(q[...,2],1e-3); u,v=q[...,0]/z*F+w/2-.5,q[...,1]/z*F+h/2-.5; ok=(q[...,2]>.2)&(u>0)&(v>0)&(u<w-1)&(v<h-1); m=ok&(q[...,2]>best); a=[cv2.remap(x,np.where(ok,u,0).astype(np.float32),np.where(ok,v,0).astype(np.float32),cv2.INTER_LINEAR) for x in (I[j],A[j],D[j])]; OI[m],OA[m],OD[m]=a[0][m],a[1][m],(a[2]/np.maximum(a[1],1e-3)/z)[m]; best[m]=q[...,2][m]
np.savez(out,rgb=OI.astype(np.float32),a=OA,d=OD); print(f'{len(e):,} splats, {time.time()-t0:.0f} s'); o=OI[...,::-1]+(1-OA[...,None])*np.array([255,0,255.]); im=cv2.imread(S+'/true.png'); k=np.r_[330*ppd:W,0:210*ppd]; y0,y1=int((e1-19)*ppd),int((e1+3)*ppd); a_=np.vstack([im[y0:y1,k],o[y0:y1,k].clip(0,255).astype(np.uint8)]); m_=a_.shape[1]//2; cv2.imwrite(out[:-4]+'.jpg',np.vstack([a_[:,:m_],a_[:,m_:2*m_]]),[1,86])

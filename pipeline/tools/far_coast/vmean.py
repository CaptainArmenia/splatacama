"""The video's frames over one layer's surface, laid on one another and averaged: vmean.py <layer> <ref> <first> <last> <step> -> v<layer>_<ref>.npz (linear light, how many frames)"""
from mix import *; from warp import see
import time
L,ref,a,z,st=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); D=np.load(S+f'l_{L}.npz')['D']; t0=time.time()
def get(n): q,ok=see(n,D=D); m=cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0; return lin(q/255.).astype(np.float32),m
R,mr=get(ref)
def one(n):
    q,m=get(n); f=shift(R,q,m&mr,win=33); k=cv2.remap(m.astype(np.float32),*(np.meshgrid(np.arange(f.shape[1],dtype=np.float32),np.arange(f.shape[0],dtype=np.float32))[i]+f[...,i] for i in (0,1)),cv2.INTER_LINEAR); p=np.maximum(put(q,f),0); w=(k>.99).astype(np.float32); near=np.exp(-(cv2.GaussianBlur(np.abs(np.log((p+.02)/(R+.02))).mean(-1),(0,0),1.5)/.12)**2)*w; return p,near,np.median(np.hypot(*f[m&mr].T))
NS=[f'f{i:03d}' for i in range(a,z+1,st) if f'f{i:03d}'!=ref and np.isfinite(cam(f'f{i:03d}')[1]).all()]; A=R*mr[...,None]; N=mr.astype(np.float32)
with ThreadPoolExecutor(5) as ex:
    for (p,w,s),n in zip(ex.map(one,NS),NS): A+=p*(w*mr)[...,None]; N+=w*mr; print(n,round(float(s),2),end=' ')
A/=np.maximum(N,1e-6)[...,None]; np.savez(S+f'v{L}_{ref}.npz',A=A.astype(np.float16),N=N.astype(np.float32)); print('frames a pixel',np.percentile(N[mr],[5,50,95]).round(1),round(time.time()-t0),'s')

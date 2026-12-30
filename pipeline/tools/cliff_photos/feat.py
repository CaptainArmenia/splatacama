"""feat.py <scene> <out.npz>   points to look at of every photo of the scene (SIFT) with the place measured there: what other pictures are fitted to"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2, os, time; from shore_lib import Shore; from concurrent.futures import ThreadPoolExecutor
E=Shore(sys.argv[1]); cv2.setNumThreads(1); t0=time.time()
def one(i):
    n=E.names[i]; d=np.zeros((E.H,E.W),np.float32); c=np.full((E.H,E.W),100,np.uint8)
    for s in ('near_a','stereo_full'):
        f=f'{E.D}/{s}/{n}.npz'
        if os.path.exists(f): z=np.load(f); q=(z['depth']>0)&(z['cost']<c)&((z['depth']<30)|(s!='near_a')); d[q]=z['depth'][q]; c[q]=z['cost'][q]
    im=cv2.cvtColor(E.photo(i).astype(np.uint8),cv2.COLOR_BGR2GRAY); im=cv2.createCLAHE(2,(8,8)).apply(im); k,D=cv2.SIFT_create(9000,contrastThreshold=.02).detectAndCompute(im,None)
    if D is None: return None
    p=np.array([q.pt for q in k]); s=np.array([q.size for q in k]); u,v=p[:,0].astype(int).clip(2,E.W-3),p[:,1].astype(int).clip(2,E.H-3)
    z=np.stack([d[v+a,u+b] for a in (-1,0,1) for b in (-1,0,1)],1); m=np.median(z,1); ok=(z.min(1)>0)&(np.ptp(z,axis=1)<.03*m)&(c[v,u]<45)
    X=np.stack([(p[:,0]-E.W/2)/E.F*m,(p[:,1]-E.H/2)/E.F*m,m],1)@E.R[i]+E.C[i]          # (SIFT counts from pixel centres: half a pixel, .02 deg)
    return X[ok].astype(np.float32),D[ok].astype(np.uint8),np.full(ok.sum(),i,np.int16),m[ok].astype(np.float32),s[ok].astype(np.float32)
with ThreadPoolExecutor(6) as ex: L=[r for r in ex.map(one,range(len(E.names))) if r]
np.savez(sys.argv[2],X=np.concatenate([l[0] for l in L]),D=np.concatenate([l[1] for l in L]),i=np.concatenate([l[2] for l in L]),z=np.concatenate([l[3] for l in L]),s=np.concatenate([l[4] for l in L])); print(sum(len(l[0]) for l in L),'points in',len(L),'photos',round(time.time()-t0),'s')

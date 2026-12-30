"""heights.py <scene> <e,n> ... [R=.5]   what height each photo's depth (stereo_full) gives for a place, within R metres of it on the plan: photo, how far, how steeply it looks down, how many of its pixels, lowest tenth, middle, highest tenth"""
import sys, os; sys.path.insert(0,'tools'); import numpy as np; from shore_lib import Shore; from concurrent.futures import ThreadPoolExecutor
s,*P=sys.argv[1:]; E=Shore(s); R=float(os.environ.get('R','.5')); Q=np.array([[float(v) for v in p.split(',')] for p in P])
def one(i):
    d=np.load(f"{E.D}/stereo_full/{E.names[i]}.npz")["depth"][::2,::2].astype(np.float32); m=E.mask(i)[::2,::2]; q=(np.stack([E.X[::2,::2]*d,E.Y[::2,::2]*d,d],-1)).astype(np.float32)@E.R[i].astype(np.float32)+E.C[i]; ok=(d>0)&(m==0); out=[]
    for e,n in Q:
        k=ok&(np.abs(q[...,0]-e)<R)&(np.abs(q[...,1]-n)<R); z=q[k][:,2]; out.append((len(z),*np.percentile(z,[10,50,90])) if len(z)>=4 else None)
    return i,out
with ThreadPoolExecutor(6) as ex: T=list(ex.map(one,[i for i in E.have if np.hypot(*(E.C[i][:2]-Q.mean(0)))<80]))
for k,(e,n) in enumerate(Q):
    L=[(np.linalg.norm(E.C[i]-np.array([e,n,o[k][2]])),i,o[k]) for i,o in T if o[k]]; L.sort(); print(f"{e:g},{n:g}: {len(L)} photos; middle heights {np.percentile([l[2][2] for l in L],[10,50,90]).round(1) if L else ''}")
    for r,i,o in L[:14]: print(f"   {E.names[i][4:8]} {r:5.1f} m, down {np.degrees(np.arcsin((E.C[i][2]-o[2])/r)):3.0f} deg, {o[0]:5d} px: {o[1]:6.2f} {o[2]:6.2f} {o[3]:6.2f}")

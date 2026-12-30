"""trim_tops.py <in.splat> <tag.npy> <out.splat> [window deg 3.5] [margin deg .35]: moved copies (tag 2) may not make narrow spikes on the skyline: seen from each visitor's place, the skyline is opened with the window, and copies above it go"""
import sys; sys.path[:0]=['tools',sys.path[0]]
import numpy as np; from scipy.ndimage import grey_opening,maximum_filter1d
from mirrored import frame
I,T,O=sys.argv[1:4]; REF=sys.argv[6:8] if len(sys.argv)>7 else None; W=float(sys.argv[4]) if len(sys.argv)>4 else 3.5; M=float(sys.argv[5]) if len(sys.argv)>5 else .35; LOOSE=150 if not REF else 60
k,Rv=frame()
def load(I,T):
    a=np.fromfile(I,np.uint8).reshape(-1,32); t=np.load(T); assert len(a)==len(t); P=(a[:,:12].copy().view(np.float32).reshape(-1,3)/k)@Rv; q=(a[:,28:].astype(np.float32)-128)/128; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-6); w,x,y,z=q.T; up=Rv[:,2]; S_=a[:,12:24].copy().view(np.float32).reshape(-1,3)/k
    R=np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x),2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3); v=np.sqrt(((R@up)**2*S_**2).sum(1))          # (rows: the splat's axes; how far it reaches up)
    return a,t,P,np.sort(S_,1)[:,1],a[:,27]>60,v
a,t,P,s,solid,tall=load(I,T); gone=np.zeros(len(a),bool); F=load(*REF) if REF else None          # (REF: a finer file and its tags: its skyline counts)
# loose bits: copies in a small heap that touches nothing else
from scipy.ndimage import label
near=(P[:,0]>-5)&(P[:,0]<110)&(P[:,1]>40)&(P[:,1]<190)&(P[:,2]>-4)&(a[:,27]>25); q=np.flatnonzero(near); v=np.floor((P[q]-[-5,40,-4])/.9).astype(int); G=np.zeros(v.max(0)+2,bool); G[tuple(v.T)]=True; lab,_=label(G,np.ones((3,3,3))); c=lab[tuple(v.T)]; n_=np.bincount(c); made=np.bincount(c,t[q]==2); loose=(n_<LOOSE)&(made>.5*n_); gone[q[loose[c]&(t[q]==2)]]=True; print('loose bits:',int(loose.sum()),'heaps,',int(gone.sum()),'splats; the biggest at',[tuple(P[q[c==j]].mean(0).round(1)) for j in np.argsort(-n_*loose)[:6]])
B=.1; n=int(360/B)
EY=[(-22.02,-1.,4.53),(-23.3,2.5,4.3),(-19.,-10.,3.6),(-12.,-18.,4.),(-21.5,4.,3.6),(-22.5,-2.,11.),(-20.,-9.,16.),(-9.,-20.,9.),(-14.5,17.5,3.4),(-22.5,6.5,3.6),(-6.,6.,3.),(-8.,21.,4.),(0.,0.,3.),(8.,-10.,5.),(-22.,8.,12.),(-10.,21.,12.),(2.,22.,8.)]
for e in EY:
    e=np.array(e); d=P-e; h=np.hypot(d[:,0],d[:,1]); el=np.degrees(np.arctan2(d[:,2]+s,h)); reach=np.degrees(np.arctan2(d[:,2]+1.6*tall,h)); az=((np.degrees(np.arctan2(d[:,0],d[:,1]))%360)/B).astype(int)%n; far=h>14
    def sky(m):          # the third highest of each column
        S=np.full(n,-90.); i=np.flatnonzero(m); o=i[np.lexsort((-el[i],az[i]))]; b=az[o]; st=np.r_[True,b[1:]!=b[:-1]]; j=np.flatnonzero(st); c=np.diff(np.r_[j,len(o)]); q=j+np.minimum(2,c-1); S[b[j]]=el[o[q]]; return S
    if F:
        mine=(el,az); d_=F[2]-e; h_=np.hypot(d_[:,0],d_[:,1]); el,az=np.degrees(np.arctan2(d_[:,2]+F[3],h_)),((np.degrees(np.arctan2(d_[:,0],d_[:,1]))%360)/B).astype(int)%n; ok=F[4]&(h_>14); S0=sky(ok&(F[1]!=2)); S2=sky(ok&(F[1]==2)); el,az=mine
    else: S0=sky(solid&far&(t!=2)); S2=sky(solid&far&(t==2)&~gone)
    S=np.maximum(S0,S2); w=int(W/B)|1; SO=grey_opening(np.tile(S,3),size=w)[n:2*n]; L=np.maximum(SO,maximum_filter1d(S0,3,mode='wrap'))+M; m=(t==2)&~gone&((el>L[az])|(reach>L[az]+.12)); gone|=m; print(e,'spikes:',int(m.sum()),'splats, up to %.1f deg above'%((el[m]-L[az[m]]).max() if m.any() else 0))
print(f'{gone.sum():,} of {(t==2).sum():,} copies go; {len(a)-gone.sum():,} splats -> {O}'); a[~gone].tofile(O); np.save(O.replace('.splat','_tag.npy'),t[~gone])

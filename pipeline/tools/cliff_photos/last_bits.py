"""last_bits.py <in.splat> <tag.npy> <out.splat> [<the computer's in.splat> <its tag.npy>]     the last touches on the joined file (Pircas de Amaro):
1. small rocks in the surf, known from one photo at eye level: right from there, but up to nine times as deep as wide, squiggles in the foam from high up. Made as deep as they are wide; what stands less than 25 cm out of the water goes, the painted sea shows it.
2. the string of flat grey filler on the water south of the big surf rock goes.
3. the shaded hollow in the far wall: a hole of 1 x 2 m through which the sunlit hillside shone. Closed with dark discs at the depth of its rim (made up, as shade is)."""
import sys; import numpy as np; from scipy.ndimage import label; sys.path[:0]=['tools',sys.path[0]]; from mirrored import frame,depth,bytes_of; import visitor; from tilelib import aim
I,T,O=sys.argv[1:4]; a=np.fromfile(I,np.uint8).reshape(-1,32); t=np.load(T); k,Rv=frame(); P=(a[:,:12].copy().view(np.float32).reshape(-1,3)/k)@Rv; EYE=np.array([-8.2,6.2]); d=P[:,:2]-EYE; r=np.hypot(*d.T); b=np.degrees(np.arctan2(d[:,0],d[:,1])); gone=np.zeros(len(a),bool)
from scipy.spatial import cKDTree
RI,RT=sys.argv[4:6] if len(sys.argv)>5 else (I,T); ra=np.fromfile(RI,np.uint8).reshape(-1,32); rt=np.load(RT); RP=(ra[:,:12].copy().view(np.float32).reshape(-1,3)/k)@Rv; rd=RP[:,:2]-EYE; rr=np.hypot(*rd.T); rb=np.degrees(np.arctan2(rd[:,0],rd[:,1]))          # (the computer's file says what is a heap, also for the phone's: that one's splats are too sparse for it)
q=np.flatnonzero((rt>0)&(rb<30)&(rr>48)&(rr<200)&(RP[:,2]<4)); v=np.floor((RP[q]-RP[q].min(0))/.35).astype(int); G=np.zeros(v.max(0)+2,bool); G[tuple(v.T)]=True; lab,n=label(G,np.ones((3,3,3))); c=lab[tuple(v.T)]; N=np.bincount(c); act={}
for j in np.flatnonzero((N>0)&(N<200)):
    p=RP[q[c==j]]; m=np.median(p,0); u=m[:2]-EYE; u/=np.linalg.norm(u); f=lambda x: np.percentile(x,97)-np.percentile(x,3)+.2; wide,deep=f(p[:,:2]@np.array([u[1],-u[0]])),f(p[:,:2]@u)
    if p[:,2].max()<-1.4 and N[j]<60 and p[:,2].max()<-2.8: act[j]=None
    elif p[:,2].max()<-1.4 and deep>1.4*wide: act[j]=(m,u,max(.2,1.1*wide/deep))
dd,nn=cKDTree(RP[q]).query(P,distance_upper_bound=.45); near=np.flatnonzero((t>0)&np.isfinite(dd)); h_=c[nn[near]]; from_=np.isin(h_,[j for j in act if act[j] is None]); gone[near[from_]]=True; nsq=0
g0=visitor.load('pirca2-05-c3',I); C6=g0['cov6']
for j in act:
    if act[j] is None: continue
    w_=near[h_==j]
    if not len(w_): continue
    m,u,sq=act[j]; U=np.array([u[0],u[1],0.]); A=np.eye(3)+(sq-1)*np.outer(U,U); X=P[w_]+(sq-1)*((P[w_]-m)@U)[:,None]*U; M=np.zeros((len(w_),3,3))
    for e_,(x_,y_) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): M[:,x_,y_]=M[:,y_,x_]=C6[w_,e_]
    M=A@M@A.T; c6=np.stack([M[:,x_,y_] for x_,y_ in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))],1); a[w_]=bytes_of(X,c6,a[w_,24:28],k,Rv); P[w_]=X; nsq+=len(w_)
horn=(P[:,0]>-30)&(P[:,0]<-26)&(P[:,1]>131)&(P[:,1]<155)&(P[:,2]<-1.2)&((np.abs(a[:,24:27].astype(int)-[49,55,66])<13).all(1)|(P[:,1]<148.6)); gone|=horn; print(f'the string of grey filler south of the big rock in the surf: {horn.sum()} splats')          # (16 m along one line of sight, live since v4: a horn on the water from high up)
print(f'small rocks in the surf: {sum(v is not None for v in act.values())} made as deep as they are wide ({nsq} splats), {sum(v is None for v in act.values())} wet patches out ({gone.sum()} splats)')
tmp=O.replace('.splat','_tmp.splat'); a.tofile(tmp)
g=visitor.load('pirca2-05-c3',tmp); import os; os.remove(tmp); H=np.array([-22.02,-1.,4.53]); E0=[H,np.array([-8.21,6.21,2.85]),np.array([-14.5,17.5,3.4]),np.array([-20.,8.,4.]),np.array([-23.3,2.5,4.3]),np.array([-19.,-10.,3.6]),np.array([-22.5,-2.,11.]),np.array([-20.9,-8.7,24.])]
ray=np.array([65.4,177.,7.2])-H; ray/=np.linalg.norm(ray); w=P-H; s=w@ray; off=np.linalg.norm(w-s[:,None]*ray,axis=1); rim=(off<2.6)&(s>90)&(s<175)&(a[:,27]>80)&(t>0)&~gone; print('rim',int(rim.sum()),'splats, from',np.percentile(s[rim],[5,25,50,75,95]).round(1),'m; colour',np.median(a[rim,24:27],0))
right=np.cross(ray,[0,0,1.]); right/=np.linalg.norm(right); up=np.cross(right,ray); X,Y=(w@right)[rim],(w@up)[rim]; A=np.c_[X,Y,np.ones(len(X))]; S_=s[rim]; keep=np.ones(len(S_),bool)
for _ in range(6): co=np.linalg.lstsq(A[keep],S_[keep],rcond=None)[0]; e=S_-A@co; keep=np.abs(e)<max(1.2,1.5*np.median(np.abs(e[keep])))
u,z=np.meshgrid(np.arange(-2.2,2.21,.22),np.arange(-1.6,1.61,.22)); u,z=u.ravel(),z.ravel(); dist=np.c_[u,z,np.ones(len(u))]@co; f=(dist+.35)[:,None]*ray+H+u[:,None]*right+z[:,None]*up          # (a hand behind the rim's surface)
Eye=[]
for e in E0: Eye.append((e,aim(e,to=f.mean(0)),4000.,500,400))
Z=depth(dict(enu=g['enu'][~gone],cov6=g['cov6'][~gone],opacity=g['opacity'][~gone]),Eye); need=np.zeros(len(f),bool)
for (e,R,F,W_,H_),zz in zip(Eye,Z):
    x=(f-e)@R.T; uu,vv=(x[:,0]/x[:,2]*F+W_/2).astype(int),(x[:,1]/x[:,2]*F+H_/2).astype(int); ok=(uu>=8)&(vv>=8)&(uu<W_-8)&(vv<H_-8); o=(zz==0)|(zz>200); hole=np.zeros(len(f),bool)
    for i in np.flatnonzero(ok): hole[i]=o[vv[i]-6:vv[i]+7,uu[i]-6:uu[i]+7].mean()>.12
    print('  from',e.round(1),'open',int(hole.sum()),'of',int(ok.sum())); need|=hole
f=f[need]; rng=np.random.default_rng(5); C=np.einsum('i,j->ij',right,right)*.2**2+np.einsum('i,j->ij',up,up)*.17**2+np.einsum('i,j->ij',ray,ray)*.05**2; c6=np.tile([C[0,0],C[0,1],C[0,2],C[1,1],C[1,2],C[2,2]],(len(f),1)); col=np.percentile(a[rim,24:27],30,axis=0); rgba=np.c_[(col[None]*rng.uniform(.75,1.25,(len(f),1))).clip(0,255),np.full(len(f),250)].astype(np.uint8); new=bytes_of(f+rng.normal(0,.04,f.shape),c6,rgba,k,Rv)
print(f'{len(f)} dark discs, colour {col.round()}'); out=np.concatenate([a[~gone],new]); out.tofile(O); np.save(O.replace('.splat','_tag.npy'),np.concatenate([t[~gone],np.full(len(new),2,t.dtype)])); print(f'{len(out):,} splats -> {O}')

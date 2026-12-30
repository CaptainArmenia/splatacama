"""ground.py <scene> <old version> <new version> <zone.npz> <points.npz> [--not 0571,0588] [--pic out.jpg]
Step 7. The painted ground of <old> as <new>, only its heights: 22 cm under the new rock, and nowhere before what two photos see behind it (sky or measured rock). --around 8: only that near the new rock; asked out to 30 m, two photos' noise let a bush-covered slope 19 m away down by 3.9 m, crinkled ground seen from above. --not: photos whose distances are noise (a middle cost of .32 and more in near_a, or taken straight down): one alone let the ground down by 9 m under real rock, hence two votes, and never
more than half a metre under a measured surface. All patches together: join their points and zones first (np.concatenate). Pictures stay hard links to the old version's: never write into them."""
import sys, os; sys.path.insert(0,'tools'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2, near_sky
from scipy.spatial import cKDTree
from scipy import ndimage as ni
from shore_lib import Land, Shore
import argparse; from of_lib import visitor, land; ap=argparse.ArgumentParser(); [ap.add_argument(k) for k in ('scene','old','new','zone','points')]; ap.add_argument('--not',dest='no',default=''); ap.add_argument('--pic'); ap.add_argument('--around',type=float,default=8.); ap.add_argument('--app',default='env2/app'); a_=ap.parse_args(); s,old,new,zf,pf,pic=a_.scene,a_.old,a_.new,a_.zone,a_.points,a_.pic; NO={q for q in a_.no.split(',') if q}; E=Shore(s); L=Land(a_.app,land(s,old)); D=f'env2/{s}'; core=np.load(zf)['core'].astype(float); z=np.load(pf); A=z['p'].astype(float); MID=(core[:,:2].min(0)+core[:,:2].max(0))/2; H=float(np.ceil((core[:,:2].max(0)-core[:,:2].min(0)).max()/2+6))
th=np.arange(L.cols)/L.cols*2*np.pi; X,Y=L.R*np.sin(th),L.R*np.cos(th); Z0=L.Z.copy(); Z=Z0.copy(); far=np.hypot(X-MID[0],Y-MID[1]); R=np.hypot(X,Y)
# 1. under the measured rock, near the new rock only
c=.2; m=int(2*H/c); g=lambda x,y:(((x-MID[0]+H)/c).astype(int),((y-MID[1]+H)/c).astype(int)); u,v=g(A[:,0],A[:,1]); low=np.full((m,m),np.inf); o=np.argsort(A[:,2]); ok=(u>=0)&(v>=0)&(u<m)&(v<m)
key=u[ok]*m+v[ok]; zz=A[ok,2]; o=np.lexsort((zz,key)); key,zz=key[o],zz[o]; st=np.flatnonzero(np.r_[True,key[1:]!=key[:-1]]); cnt=np.diff(np.r_[st,len(key)]); low.ravel()[key[st]]=zz[st+(cnt*.05).astype(int)]
w=np.zeros((m,m),bool); u,v=g(core[:,0],core[:,1]); ok=(u>=0)&(v>=0)&(u<m)&(v<m); w[u[ok],v[ok]]=True; dist=ni.distance_transform_edt(~w)*c          # metres (plan) from the new rock
lo5=ni.minimum_filter(low,5); under=np.full(Z.shape,np.inf)
u,v=g(X,Y); ok=(u>=0)&(v>=0)&(u<m)&(v<m); near=np.zeros(Z.shape,bool); near[ok]=dist[u[ok],v[ok]]<1.5
out=near&~L.ins; under[out]=lo5[u[out],v[out]]
yy,xx=np.mgrid[0:m,0:m]; gx,gy=(yy+.5)*c-H+MID[0],(xx+.5)*c-H+MID[1]; gr=np.hypot(gx,gy); gb=(np.arctan2(gx,gy)%(2*np.pi))/(2*np.pi)*L.cols; hot=dist<1.5
for k in range(L.inner):          # the inner rings stand 1.5 to 3 m apart: under everything between the rings on either side
    r0,r1=(L.R[k-1,0] if k else 0),L.R[k+1].min(); ring=(gr>=r0-c)&(gr<=r1+c)&hot&np.isfinite(low)
    if not ring.any(): continue
    b=gb[ring]; q=low[ring]; w_=max(5,1.2/max(L.R[k,0],.5)/(2*np.pi)*L.cols)
    for t in np.unique(b.astype(int)): d=np.abs((b-t+L.cols/2)%L.cols-L.cols/2); under[k,t]=q[d<=w_].min()
f=np.isfinite(under); Z[f]=np.minimum(Z[f],under[f]-.22); print(f'under the new rock: {int((Z<Z0-.02).sum()):,} points lower, half of them by {np.median((Z0-Z)[Z<Z0-.02]):.2f} m, at most {(Z0-Z).max():.1f}')
# 2. nowhere before what a photo shows behind it
away=cKDTree(core[:,:2]).query(np.c_[X.ravel(),Y.ravel()],distance_upper_bound=a_.around,workers=8)[0].reshape(X.shape); I=np.nonzero(np.isfinite(away)&(R>7)); P=np.c_[X[I],Y[I]]; h=Z[I].copy(); h1=h.copy(); FR=[]
for i,n in enumerate(E.names):
    f_=f'{D}/near_a/{n}.npz'
    try: q=np.load(f_)
    except OSError: continue
    if n[4:8] in NO: continue
    d=near_sky.clear(D,n,np.where(q['cost']<100,q['depth'],0).astype(np.float32),through=True); 
    e=np.where(d<=0,0,d).astype(np.float32); FR.append((E.R[i],E.C[i],cv2.erode(e,np.ones((7,7),np.uint8))))
print(len(FR),'photos asked')
todo=np.arange(len(h)); fl=float(np.percentile(A[:,2],1))-1; dn_,jn_=cKDTree(A[:,:2]).query(P,distance_upper_bound=.5,workers=8); lowest=np.full(len(h),fl); k_=np.isfinite(dn_); u_,v_=g(P[k_,0],P[k_,1]); in_=(u_>=0)&(v_>=0)&(u_<m)&(v_<m); q_=np.flatnonzero(k_)[in_]; l_=lo5[u_[in_],v_[in_]]; lowest[q_]=np.where(np.isfinite(l_),l_-.5,fl); floor_=np.minimum(lowest,h)          # (where rock was measured, never more than half a metre under it)
for k in range(90):
    V=np.c_[P[todo],h[todo]]; bad=np.zeros(len(todo),np.uint8)
    for Rm,C,e in FR:
        c_=(V-C)@Rm.T; zc=np.maximum(c_[:,2],.1); u=(c_[:,0]/zc*E.F+E.W/2).astype(int); v=(c_[:,1]/zc*E.F+E.H/2).astype(int); g_=(c_[:,2]>1)&(u>=0)&(v>=0)&(u<E.W)&(v<E.H); bad[g_]+=e[v[g_],u[g_]]>1.012*c_[g_,2]+.3
    b=(bad>=2)&(h[todo]>floor_[todo]); h[todo[b]]=np.maximum(h[todo[b]]-.15,floor_[todo[b]]); todo=todo[b]
    if not len(todo): break
dz=h1-h; m_=dz>.01; h=np.where(m_,np.maximum(h-.1,floor_),h); print(f'before what the photos show behind it stood {int(m_.sum()):,} of {len(h):,} points: lowered by {np.median(dz[m_]) if m_.any() else 0:.2f} m (half), at most {dz.max():.1f}'); j=np.argsort(-dz)[:6]; print([(P[a].round(1).tolist(),round(float(h1[a]),1),round(float(h[a]),1)) for a in j]); Z[I]=h
w_=(Z0-Z>1)&(away>1.5); w_=np.argwhere(w_&(cKDTree(A[:,:2]).query(np.c_[X.ravel(),Y.ravel()],distance_upper_bound=1.,workers=8)[0].reshape(X.shape)>1))
if len(w_): print('LOOK AT: lowered by over 1 m where no rock was measured:',sorted({(int(round(X[i,j])),int(round(Y[i,j]))) for i,j in w_})[:12])
L.Z=Z; L.save(land(s,new)); print('->',land(s,new))
if pic:
    n=900; im=np.zeros((n,n,3),np.uint8); sc=n/(2*H+12); dd=Z0-Z; px=lambda x,y:((x-MID[0]+H+6)*sc,(MID[1]+H+6-y)*sc); a,b=px(X,Y); ok=(a>=0)&(b>=0)&(a<n)&(b<n); col=cv2.applyColorMap((np.clip(dd/4,0,1)*255).astype(np.uint8),cv2.COLORMAP_INFERNO)
    for i_,j_ in zip(*np.nonzero(ok)): cv2.circle(im,(int(a[i_,j_]),int(b[i_,j_])),2,tuple(int(q) for q in col[i_,j_]),-1)
    cv2.imwrite(pic,im)

"""two_flights_fit.py <points of A> <points of B> <east,north> <out.npz>   how scene B's frame lies in scene A's, for tools/two_flights.py: k, R, t (a place x of B lies at k*R@x + t in A).

From the same distinctive points measured by both flights: tools/cliff_photos/feat.py <scene> <file> collects each scene's (under a minute, 3 GB). <east,north>: where B's middle lies in A's frame, roughly, from the sites' latitude and
longitude (5 m off does no harm). Pairs are looked for within 8 m of where they should be, a turn, a shift and a scale found among many wrong ones, then fitted to the right ones. Ña María, 28 Dec 2026: 2,996 pairs within 15 cm, half of
them within 2.5 cm, the same in the east, west, north and south: about a minute, 0.6 GB. If the thirds at the end differ by more than a few cm, one of the two is bent: then both flights belong in one tools/sfm.sh. Run it with tools/uvp.sh."""
import numpy as np, cv2, sys
from scipy.spatial import cKDTree
a,b=np.load(sys.argv[1]),np.load(sys.argv[2]); A,B=a['X'].astype(float),b['X'].astype(float); off=np.array([*(float(v) for v in sys.argv[3].split(',')),0.]); print(len(A),len(B),'points; middle heights',np.median(A[:,2]).round(2),np.median(B[:,2]).round(2))
# only where both flights have points, at a like distance from the camera
ta=cKDTree(A[:,:2]); tb=cKDTree(B[:,:2]+off[:2]); ia=np.flatnonzero(np.isfinite(tb.query(A[:,:2],distance_upper_bound=4,workers=6)[0])&(a['z']<45)); ib=np.flatnonzero(np.isfinite(ta.query(B[:,:2]+off[:2],distance_upper_bound=4,workers=6)[0])&(b['z']<60)); print('where both have some:',len(ia),len(ib))
PA=np.unique(a['i'][ia]); P,Q,W=[],[],[]
fl=lambda D: cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
D2=b['D'][ib].astype(np.float32); J2=b['i'][ib]
for k in PA:          # photo by photo of the first flight against all of the second's points: the best against the second best that lies elsewhere
    i=ia[a['i'][ia]==k]
    if len(i)<30: continue
    m=fl(0); m.add([D2]); m.train(); R=m.knnMatch(a['D'][i].astype(np.float32),k=6)
    for q,r in zip(i,R):
        x=B[ib[r[0].trainIdx]]; other=[t for t in r[1:] if np.linalg.norm(B[ib[t.trainIdx]]-x)>.5]
        if (not other or r[0].distance<.8*other[0].distance) and np.linalg.norm(x[:2]+off[:2]-A[q,:2])<8: P.append(x); Q.append(A[q]); W.append((k,J2[r[0].trainIdx]))
P,Q,W=np.array(P),np.array(Q),np.array(W); print(len(P),'pairs')
def umeyama(p,q,scale=True):
    mp,mq=p.mean(0),q.mean(0); U,s,Vt=np.linalg.svd((q-mq).T@(p-mp)/len(p)); d=np.eye(3); d[2,2]=np.sign(np.linalg.det(U@Vt)); R=U@d@Vt; k=(s*np.diag(d)).sum()/((p-mp)**2).sum(1).mean() if scale else 1.; return k,R,mq-k*R@mp
rng=np.random.default_rng(0); best=(0,None)
for _ in range(60000):
    j=rng.choice(len(P),3,replace=False); p,q=P[j],Q[j]; dp=np.linalg.norm(p-p[[1,2,0]],axis=1)
    if dp.min()<1.5: continue
    dq=np.linalg.norm(q-q[[1,2,0]],axis=1); r=dq/dp
    if r.max()/r.min()>1.05 or abs(r.mean()-1)>.08: continue
    k,R,t=umeyama(p,q); 
    if R[2,2]<.99: continue
    e=np.linalg.norm(k*P@R.T+t-Q,axis=1); n=(e<.25).sum()
    if n>best[0]: best=(n,(k,R,t))
n,(k,R,t)=best; print('first guess holds for',n,'pairs')
for th in (.4,.3,.2,.15,.15,.12):
    e=np.linalg.norm(k*P@R.T+t-Q,axis=1); g=e<th; k,R,t=umeyama(P[g],Q[g])
e=np.linalg.norm(k*P@R.T+t-Q,axis=1); g=e<.15; az=np.degrees(np.arctan2(R[0,1],R[0,0])); print(f'{g.sum()} pairs within 15 cm, half of them within {np.median(e[g])*100:.1f} cm; scale {k:.5f}, turned {az:.3f} deg about the vertical, leaning {np.degrees(np.arccos(R[2,2])):.3f} deg, shift {t.round(3).tolist()}; from {len(set(W[g,0]))} and {len(set(W[g,1]))} photos; the places',np.percentile(Q[g],[0,50,100],0).round(1).tolist())
np.savez(sys.argv[4],k=k,R=R,t=t,P=P[g],Q=Q[g])
# is it the same everywhere? thirds of the places by east and by north
for ax,nm in ((0,'east'),(1,'north'),(2,'up')):
    o=np.argsort(Q[g,ax]); r=(k*P[g]@R.T+t-Q[g])[o]; print(nm,[np.median(q,0).round(3).tolist() for q in np.array_split(r,3)])

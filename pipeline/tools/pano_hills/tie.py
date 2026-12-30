# the second pirca's measured points in the first one's frame: moved and turned a little until their crest lies on the skyline that the first one's panorama shows. Checked on bearings left out, and on ground that both measured
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.optimize import minimize; from scipy.spatial import cKDTree
S=sys.argv[1]; L=np.load(S+'/lift.npz'); sky,pp,e1=L['sky'],int(L['ppd']),float(L['e1']); C=np.load(S+'/true.npz')['C']; top=np.array([e1-(~sky[:,x]).argmax()/pp for x in range(sky.shape[1])])          # the skyline, 12 a degree
z=np.load('env2/pirca2-10-b/points.npz'); a,b_=np.load('env2/pirca2-09-b/surface.npz'),np.load('env2/pirca2-10-b/surface.npz'); h=float(a['sea'])-float(b_['sea']); sc=json.load(open('scenes.json')); u,v=sc['pirca2-09-b'],sc['pirca2-10-b']; off=np.array([(v['lng']-u['lng'])*111320*math.cos(math.radians(u['lat'])),(v['lat']-u['lat'])*110860,h]); print('by GPS and sea level: move by',off.round(1))
X=z['xyz'].astype(float); m=(z['views']>=3)&(np.hypot(X[:,0],X[:,1])>90)&(np.hypot(X[:,0],X[:,1])<330); X,K=X[m],z['rgb'][m]; print(m.sum(),'points of the second scene, 90 to 330 m from it')
def put(q,X=X): c,s=math.cos(q[3]),math.sin(q[3]); return np.stack([X[:,0]*c+X[:,1]*s,-X[:,0]*s+X[:,1]*c,X[:,2]],1)+off+np.array(q[:3])
def crest(q,b0=126,b1=205,w=.25):          # highest of them per quarter degree, from the first panorama
    d=put(q)-C; r=np.hypot(d[:,0],d[:,1]); b=np.degrees(np.arctan2(d[:,0],d[:,1]))%360; e=np.degrees(np.arctan2(d[:,2],r)); k=((b-b0)/w).astype(int); ok=(b>=b0)&(b<b1)&(r>60)&(r<330); n=int((b1-b0)/w); o=np.lexsort((e[ok],k[ok])); kk,ee,rr=k[ok][o],e[ok][o],r[ok][o]; last=np.searchsorted(kk,np.arange(n),side='right')-1; cnt=np.bincount(kk,minlength=n); i=np.maximum(last-np.minimum(cnt//50,8),0); return np.where(cnt>40,ee[i],np.nan),np.where(cnt>40,rr[i],np.nan),b0+(np.arange(n)+.5)*w
def cost(q,part=None):
    e,r,b=crest(q); t=np.array([np.median(top[int((x-.125)*pp):int((x+.125)*pp)+1]) for x in b]); d=t-e; ok=np.isfinite(d); 
    if part is not None: ok&=(np.floor(b/4)%2==part)
    d=d[ok]; near=np.abs(d)<2.5; d=np.where(d<0,-3*d,d); return np.minimum(d,2.5).mean()+(q[2]/6)**2*.02+(np.hypot(q[0],q[1])/15)**2*.05          # (what stands above the skyline is worse than what stays under it: not all of the crest was measured)
best=None
for e0 in (-5,0,5):
    for n0 in (-5,0,5):
        r=minimize(cost,[e0,n0,0,0],method='Nelder-Mead',options=dict(initial_simplex=np.array([[e0,n0,0,0],[e0+3,n0,0,0],[e0,n0+3,0,0],[e0,n0,.8,0],[e0,n0,0,.01]]),maxiter=160,xatol=.02,fatol=1e-4))
        if best is None or r.fun<best.fun: best=r
print('as it stands: off the skyline by %.2f deg; best: %.2f, moved by'%(cost([0,0,0,0]),best.fun),best.x[:3].round(2),'m, turned',np.degrees(best.x[3]).round(2),'deg')
for part in (0,1): r=minimize(lambda q:cost(q,part),best.x,method='Nelder-Mead',options=dict(maxiter=120,xatol=.02,fatol=1e-4)); print('  from half of the bearings:',r.x[:3].round(2),np.degrees(r.x[3]).round(2),'; the other half then off by %.2f'%cost(r.x,1-part))
e,r,b=crest(best.x); print('bearing: skyline | their crest, metres away'); print('; '.join(f'{b[i]:.0f}: {top[int(b[i]*pp)]:.1f}|{e[i]:.1f}, {r[i]:.0f}' for i in range(0,len(b),10) if np.isfinite(e[i])))
Y=put(best.x); w=np.load('shore/pirca2-09-b/w.npz'); tr=cKDTree(w['p'][w['firm']].astype(float)); d,i=tr.query(Y[::7],workers=6); print('where both scenes measured: %d of the second'"'"'s points within 3 m of the first'"'"'s, half of these within %.2f m'%((d<3).sum(),np.median(d[d<3]))); np.savez(S+'/tie.npz',q=best.x,off=off,p=Y.astype(np.float32),k=K)

# the second pirca's measured points in the first one's frame: moved and turned a little until their crest lies on the skyline that the first one's panorama shows. Checked on bearings left out, and on ground that both measured
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.optimize import minimize; from scipy.spatial import cKDTree
S=sys.argv[1]; L=np.load(S+'/lift.npz'); sky,pp,e1=L['sky'],int(L['ppd']),float(L['e1']); C=np.load(S+'/true.npz')['C']; top=np.array([e1-(~sky[:,x]).argmax()/pp for x in range(sky.shape[1])])          # the skyline, 12 a degree
z=np.load('env2/pirca2-10-b/points.npz'); a,b_=np.load('env2/pirca2-09-b/surface.npz'),np.load('env2/pirca2-10-b/surface.npz'); h=float(a['sea'])-float(b_['sea']); sc=json.load(open('scenes.json')); u,v=sc['pirca2-09-b'],sc['pirca2-10-b']; off=np.array([(v['lng']-u['lng'])*111320*math.cos(math.radians(u['lat'])),(v['lat']-u['lat'])*110860,h]); 0 and print('by GPS and sea level: move by',off.round(1))
X=z['xyz'].astype(float); m=(z['views']>=3)&(np.hypot(X[:,0],X[:,1])>90)&(np.hypot(X[:,0],X[:,1])<330); X,K=X[m],z['rgb'][m]; 0 and print(m.sum(),'points of the second scene, 90 to 330 m from it')
def put(q,X=X): c,s=math.cos(q[3]),math.sin(q[3]); return np.stack([X[:,0]*c+X[:,1]*s,-X[:,0]*s+X[:,1]*c,X[:,2]],1)+off+np.array(q[:3])
def crest(q,b0=126,b1=205,w=.25):          # highest of them per quarter degree, from the first panorama
    d=put(q)-C; r=np.hypot(d[:,0],d[:,1]); b=np.degrees(np.arctan2(d[:,0],d[:,1]))%360; e=np.degrees(np.arctan2(d[:,2],r)); k=((b-b0)/w).astype(int); ok=(b>=b0)&(b<b1)&(r>60)&(r<330); n=int((b1-b0)/w); o=np.lexsort((e[ok],k[ok])); kk,ee,rr=k[ok][o],e[ok][o],r[ok][o]; last=np.searchsorted(kk,np.arange(n),side='right')-1; cnt=np.bincount(kk,minlength=n); i=np.maximum(last-np.minimum(cnt//50,8),0); return np.where(cnt>40,ee[i],np.nan),np.where(cnt>40,rr[i],np.nan),b0+(np.arange(n)+.5)*w
def cost(q,part=None):
    e,r,b=crest(q); t=np.array([np.median(top[int((x-.125)*pp):int((x+.125)*pp)+1]) for x in b]); d=t-e; ok=np.isfinite(d); 
    if part is not None: ok&=(np.floor(b/4)%2==part)
    d=d[ok]; near=np.abs(d)<2.5; d=np.where(d<0,-3*d,d); return np.minimum(d,2.5).mean()+(q[2]/6)**2*.02+(np.hypot(q[0],q[1])/15)**2*.05          # (what stands above the skyline is worse than what stays under it: not all of the crest was measured)

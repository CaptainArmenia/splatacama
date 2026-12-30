"""panoreg.py <work>   the 360 photo's matches with measured points, then its place and turn; what is left over by direction"""
import sys; sys.path[:0]=['tools/pano_hills','tools']; from panolib import *; import time; from shore_lib import Shore; from concurrent.futures import ThreadPoolExecutor; from scipy.spatial import cKDTree; from scipy.optimize import least_squares
W0=sys.argv[1]; cv2.setNumThreads(1); t0=time.time(); P=Pano('pirca2-05','~/datasets/pircas360/DJI_0281.JPG').load(); s=1.5; g=cv2.resize(cv2.cvtColor(P.im,cv2.COLOR_BGR2GRAY),None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA); H,W=g.shape; y0,y1=int(H*.36),int(H*.76); cl=cv2.createCLAHE(2,(8,8))
def feat(j):
    a,b=j*W//12,(j+1)*W//12; p=60; x=np.arange(a-p,b+p)%W; k,d=cv2.SIFT_create(9000,contrastThreshold=.02).detectAndCompute(cl.apply(g[y0:y1][:,x]),None); q=np.array([v.pt for v in k]); ok=(q[:,0]>=p)&(q[:,0]<b-a+p); return np.stack([(q[ok,0]-p+a+.5)*s,(q[ok,1]+y0+.5)*s],1),d[ok].astype(np.float32),np.array([v.size for v in k])[ok]*s
with ThreadPoolExecutor(6) as ex: L=list(ex.map(feat,range(12)))
p=np.concatenate([l[0] for l in L]); d=np.concatenate([l[1] for l in L]); sz=np.concatenate([l[2] for l in L]); WF,HF=P.W,P.H; tr=cKDTree(np.stack([p[:,0]%WF,p[:,1]],1),boxsize=[WF,1e6]); print(len(p),'features',round(time.time()-t0),'s')
F=np.load(W0+'/feat.npz'); X,D,I,SZ,Z=F['X'].astype(float),F['D'],F['i'],F['s'],F['z']; per=WF/2/np.pi
def one(i):
    at=np.flatnonzero(I==i); at=at[np.random.default_rng(i).permutation(len(at))[:4000]]; q=X[at]-P.C; r=np.linalg.norm(q,axis=1); at,q,r=at[r>2],q[r>2],r[r>2]; u,v=P.pix(q); u,v=u+.5,v+.5; near=tr.query_ball_point(np.stack([u%WF,v],1),per*(.013+.5/r).clip(0,.1)); want=SZ[at]*(Z[at]/1446.4)/r*per; o=[]
    for a,x,l,ws in zip(at,q,near,want):
        l=np.array(l,int); l=l[(sz[l]>ws*.45)&(sz[l]<ws*2.2)] if len(l) else l
        if len(l)<1: continue
        f=np.linalg.norm(d[l]-D[a].astype(np.float32),axis=1); b=f.argmin(); far=np.linalg.norm(p[l]-p[l[b]],axis=1)>8; sec=f[far].min() if far.any() else 400.
        if f[b]<.8*min(sec,400.) and f[b]<300: o.append((a,l[b],i))
    return o
with ThreadPoolExecutor(6) as ex: M=np.array([r for l in ex.map(one,range(int(I.max())+1)) for r in l])
A,B=X[M[:,0]],p[M[:,1]]; lon=(B[:,0]/WF-.5)*2*np.pi; lat=(.5-B[:,1]/HF)*np.pi; ray=np.stack([np.cos(lat)*np.sin(lon),np.sin(lat),-np.cos(lat)*np.cos(lon)],-1); print(len(M),'matches',round(time.time()-t0),'s')
def err(v,k=slice(None)): Rm=P.M@cv2.Rodrigues(v[:3])[0]; q=A[k]-(P.C+v[3:]); q/=np.linalg.norm(q,axis=1,keepdims=True); return np.degrees(np.linalg.norm(np.cross(ray[k]@Rm.T,q),axis=1))
v=np.zeros(6); k=np.ones(len(A),bool)
for th in (2.,1.2,.9,.7,.6): e=err(v); k=e<th; v=least_squares(lambda x:np.cross(ray[k]@(P.M@cv2.Rodrigues(x[:3])[0]).T,(lambda q:q/np.linalg.norm(q,axis=1,keepdims=True))(A[k]-(P.C+x[3:]))).ravel()*57.3,v,loss='soft_l1',f_scale=.15).x; e=err(v); print(f'within {th}: {k.sum()} matches, half within {np.median(e[k]):.3f} deg; moved',v[3:].round(3),'turned',np.degrees(v[:3]).round(3))
np.savez(W0+'/pano_m.npz',X=A,ray=ray,photo=M[:,2],v=v,C=P.C+v[3:],M=P.M@cv2.Rodrigues(v[:3])[0],e=err(v)); print(round(time.time()-t0),'s')

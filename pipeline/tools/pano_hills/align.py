# how far the panorama's pieces lie from the measured points: by matching small patches; then the turn and the place that fit them best
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.optimize import least_squares
S=sys.argv[1]; P=Pano('pirca2-09','~/datasets/pircas360/DJI_0175.JPG').load(); z=np.load('env2/pirca2-09-b/points.npz'); m=(z['views']>=2)&(np.hypot(z['xyz'][:,0]-P.C[0],z['xyz'][:,1]-P.C[1])>14); X,K=z['xyz'][m].astype(float),z['rgb'][m]; print(m.sum(),'points'); ppd=20; e0,e1=-14,20; W,H=360*ppd,(e1-e0)*ppd
def draw(C,M=None):
    q=X-C; r=np.linalg.norm(q,axis=1); b=np.degrees(np.arctan2(q[:,0],q[:,1]))%360; e=np.degrees(np.arcsin(q[:,2]/r)); ok=(e>e0)&(e<e1); x,y=(b[ok]*ppd).astype(int)%W,((e1-e[ok])*ppd).astype(int).clip(0,H-1); o=np.argsort(-r[ok]); Z=np.zeros((H,W),np.float32); G=np.zeros((H,W,3),np.float32); Z[y[o],x[o]]=r[ok][o]; G[y[o],x[o]]=K[ok][o][:,::-1]; return Z,G
lum=lambda g:g@np.array([.11,.59,.3],np.float32)
def shifts(C,look):
    Z,G=draw(C); D=rays(0,360,e0,e1,ppd); im=lum(look(D).astype(np.float32)); g=lum(G); have=(Z>0).astype(np.float32); w=cv2.GaussianBlur(have,(0,0),1.0); g=cv2.GaussianBlur(g*have,(0,0),1.0)/np.maximum(w,.05); full=w>.25; L=[]; n,s=40,14
    for y in range(s+n,H-s-n,n):
        for x in range(s+n,W-s-n,n):
            t,k=g[y-n:y+n,x-n:x+n],full[y-n:y+n,x-n:x+n]
            if k.mean()<.9 or t[k].std()<9: continue
            t=np.where(k,t,t[k].mean()); a=im[y-n-s:y+n+s,x-n-s:x+n+s]; c=cv2.matchTemplate(a,t.astype(np.float32),cv2.TM_CCOEFF_NORMED); _,v,_,(px,py)=cv2.minMaxLoc(c)
            if v<.6 or px in(0,2*s) or py in(0,2*s): continue
            f=lambda q0,q1,q2:0 if abs(q0-2*q1+q2)<1e-9 else .5*(q0-q2)/(q0-2*q1+q2); L.append((x,y,px-s+f(*c[py,px-1:px+2]),py-s+f(*c[py-1:py+2,px]),v,np.median(Z[y-n:y+n,x-n:x+n][Z[y-n:y+n,x-n:x+n]>0])))
    L=np.array(L); return L[np.isfinite(L).all(1)&(L[:,5]>5)]
if __name__=='__main__':
    L=shifts(P.C,lambda d:P.look(d,1)); print(len(L),'patches; shift in degrees, median across %.3f up %.3f; spread (half of them within) %.3f'%(np.median(L[:,2])/ppd,-np.median(L[:,3])/ppd,np.median(np.hypot(L[:,2]-np.median(L[:,2]),L[:,3]-np.median(L[:,3])))/ppd))
    b=np.radians((L[:,0]+.5)/ppd); e=np.radians(e1-(L[:,1]+.5)/ppd); b2=np.radians((L[:,0]+.5+L[:,2])/ppd); e2=np.radians(e1-(L[:,1]+.5+L[:,3])/ppd); d=lambda b,e:np.stack([np.cos(e)*np.sin(b),np.cos(e)*np.cos(b),np.sin(e)],-1); Q=P.C+d(b,e)*L[:,5:6]; seen=d(b2,e2)          # where the measured place is; the direction in which the panorama shows it
    R=lambda w:cv2.Rodrigues(np.asarray(w,float))[0]
    def err(v): q=Q-(P.C+v[3:]); q/=np.linalg.norm(q,axis=1,keepdims=True); s=seen@R(v[:3]).T; return np.degrees(np.cross(s,q)).ravel()
    r=least_squares(err,np.zeros(6),loss='soft_l1',f_scale=.05); n=np.linalg.norm(err(r.x).reshape(-1,3),axis=1); n0=np.linalg.norm(err(np.zeros(6)).reshape(-1,3),axis=1); print('before: half within %.3f deg, nine of ten within %.3f; after a turn of'%(np.median(n0),np.percentile(n0,90)),np.degrees(r.x[:3]).round(3),'deg and a move of',r.x[3:].round(2),'m: half within %.3f, nine of ten %.3f'%(np.median(n),np.percentile(n,90)))
    for a in range(0,360,30):
        k=(np.degrees(b)>=a)&(np.degrees(b)<a+30)
        if k.sum()>3: print('  bearing %3d-%3d: %3d patches, left over %.3f deg'%(a,a+30,k.sum(),np.median(n[k])))
    np.savez(S+'/align.npz',turn=r.x[:3],move=r.x[3:],L=L)

# the panorama's colours put to the scene's: fitted where both show the same measured ground
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.ndimage import gaussian_filter
S=sys.argv[1]; ppd=24; e0,e1=-14,22; im=cv2.imread(S+'/true.png')[...,::-1].astype(np.float32)/255; z=np.load(S+'/seen_s.npz'); T=np.load(S+'/true.npz'); H=np.load(S+'/hill.npz'); full=cv2.resize(np.nan_to_num(H['full']),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST); a,d=z['a'],z['d']; rgb=z['rgb']/255/np.maximum(a[...,None],1e-3)
dec=lambda v:np.where(v<=.04045,v/12.92,((np.clip(v,0,None)+.055)/1.055)**2.4); enc=lambda v:np.where(v<=.0031308,v*12.92,1.055*np.clip(v,0,None)**(1/2.4)-.055)
g=lambda x,s:np.stack([gaussian_filter(x[...,k],s,mode=('nearest','wrap')) for k in range(3)],-1) if x.ndim==3 else gaussian_filter(x,s,mode=('nearest','wrap'))
ok=(a>.97)&(d>14)&(d<200); P_,S_=dec(im),dec(rgb); w=ok.astype(np.float32); s=5; W=g(w,s); A=g(P_*w[...,None],s)/np.maximum(W,1e-3)[...,None]; B=g(S_*w[...,None],s)/np.maximum(W,1e-3)[...,None]; m=(W>.9); m[:, :]&=True; ys,xs=np.nonzero(m); k=np.random.default_rng(0).permutation(len(ys))[:120000]; ys,xs=ys[k],xs[k]; X,Y=np.log(A[ys,xs]+.002),np.log(B[ys,xs]+.002); b=(xs+.5)/ppd; f=np.concatenate([X,X.mean(1,keepdims=True)**2,np.ones((len(X),1))],1)
def rob(F,y):
    w_=np.ones(len(y))
    for _ in range(20): c=np.linalg.lstsq(F*w_[:,None],y*w_,rcond=None)[0]; w_=1/np.sqrt(np.maximum(np.abs(y-F@c),.03))
    return c
print('panorama against the scene, stops:',np.round(np.median(Y-X,0)/np.log(2),2).tolist()); C_=np.stack([rob(f,Y[:,j]) for j in range(3)],1); R=Y-f@C_; print('one rule for all: left over, stops (median of |.|, 90%):',np.round(np.median(np.abs(R),0)/np.log(2),3),np.round(np.percentile(np.abs(R),90,0)/np.log(2),3)); print(np.round(C_,2).tolist())
lum=X.mean(1); q=np.quantile(lum,[0,.1,.3,.5,.7,.9,1])
for i in range(6): j=(lum>=q[i])&(lum<=q[i+1]); print('  brightness %.2f'%np.exp(lum[j].mean()),'pano',np.round(enc(np.exp(X[j].mean(0)))*255).tolist(),'scene',np.round(enc(np.exp(Y[j].mean(0)))*255).tolist(),'rule',np.round(enc(np.exp((f@C_)[j].mean(0)))*255).tolist())
for u in range(0,360,30): j=(b>=u)&(b<u+30); print(f'  bearing {u}-{u+30}: {j.sum()} left over (stops)',np.round(np.median(R[j],0)/np.log(2),2).tolist() if j.sum()>50 else '-')
# what is left over, by place, smoothed over 8 degrees
O=np.stack([np.log(A[...,k]+.002) for k in range(3)],-1); Fd=np.concatenate([O,O.mean(-1,keepdims=True)**2,np.ones(O.shape[:2]+(1,))],-1); res=np.clip(np.log(B+.002)-Fd@C_,-.7,.7)*m[...,None]; mm=m.astype(np.float32); s2=4*ppd; near=g(res,s2)/np.maximum(g(mm,s2),1e-3)[...,None]*np.clip(g(mm,s2)/.05,0,1)[...,None]
Li=np.log(P_+.002); Fi=np.concatenate([Li,Li.mean(-1,keepdims=True)**2,np.ones(Li.shape[:2]+(1,))],-1); out=enc((np.exp(Fi@C_+near)-.002).clip(0,1)); np.savez(S+'/tone.npz',C=C_,near=near.astype(np.float32)); cv2.imwrite(S+'/toned.png',(out[...,::-1]*255).round().clip(0,255).astype(np.uint8))
o=(out*255).round().clip(0,255).astype(np.uint8)[...,::-1]; mix=o.copy(); r_=(rgb*255).clip(0,255).astype(np.uint8)[...,::-1]; c=a>.9; mix[c]=r_[c]; k=np.r_[330*ppd:360*ppd,0:210*ppd]; y0,y1=int((e1-19)*ppd),int((e1+3)*ppd); A_=np.vstack([mix[y0:y1,k],o[y0:y1,k]]); m_=A_.shape[1]//2; cv2.imwrite(S+'/tone.jpg',np.vstack([A_[:,:m_],A_[:,m_:2*m_]]),[1,88])

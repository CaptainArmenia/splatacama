"""From the video's colours to the photos' (scene light): fitted where both show the same; tone.npz (coefficients) + what is left over"""
from mix import *
RAT={'0234':(1,1,1),'0233':(.773,.744,.747),'0269':(.976,.957,.974),'0268':(.976,.95,.96),'0267':(.979,.937,.943),'0265':(1.01,.97,.979),'0266':(.99,.955,.96)}
def photo(n,L):          # a photo over a layer, in the common light
    p=cv2.imread(S+f'w{L}/{n}.png',-1); m=cv2.erode((p[...,3]>0).astype(np.uint8),np.ones((5,5),np.uint8))>0; return (lin(p[...,:3]/255.)*T[NAMES.index(n)][::-1]*np.array(RAT[n])).astype(np.float32),m
def vid(f): z=np.load(S+f'v{f}.npz'); A=np.nan_to_num(z['A'].astype(np.float32)); return np.maximum(A,0),(z['N']>.9)
feat=lambda q:(lambda l:np.stack([l[...,0]*0+1,l[...,0],l[...,1],l[...,2],l[...,0]**2,l[...,1]**2,l[...,2]**2,l[...,0]*l[...,1],l[...,1]*l[...,2],l[...,0]*l[...,2]],-1))(np.log(np.maximum(q,.004))+2.)
def apply(q,K): return np.exp(feat(q)@K-2.).astype(np.float32)
def fit(x,y,ridge=3e-4,rounds=6):
    F=feat(x); Yy=np.log(np.maximum(y,.004))+2.; w=np.ones(len(x)); R=np.eye(10)*ridge*len(x); I=np.zeros((10,3)); I[1,0]=I[2,1]=I[3,2]=1
    for _ in range(rounds): G=F*w[:,None]; K=np.linalg.solve(F.T@G+R,F.T@(w[:,None]*Yy)+R@I); r=np.abs(F@K-Yy).max(1); s=np.median(r)*1.5; w=1/(1+(r/s)**2)
    return K,r
def pairs(A,ma,Ph,mp,box,sig=2.5,step=3,win=49):
    x0,x1,e0,e1=box; sl=(slice(Y(e1),Y(e0)),slice(X(x0),X(x1))); a,p=A[sl],Ph[sl]; m=(ma&mp)[sl]; f=shift(p,a,m,win=win); a=np.maximum(put(a,f),0); g=lambda q:cv2.GaussianBlur(q*m[...,None].astype(np.float32),(0,0),sig)/np.maximum(cv2.GaussianBlur(m.astype(np.float32),(0,0),sig),1e-3)[...,None]; k=cv2.erode(m.astype(np.uint8),np.ones((9,9),np.uint8))>0; a2,p2=g(a)[k][::step],g(p)[k][::step]; blue=(a2[:,0]>1.25*a2[:,2])&(a2[:,0]>.05); return a2[~blue],p2[~blue]          # without water and sky
if __name__=='__main__':
    X1,Y1=[],[]
    for v_,ph_,L,box in (('M_f051','0234','M',(34,49,-1.0,2.2)),('M_f051','0234','M',(50,66,.9,2.4)),('M_f070','0234','M',(56,66,.9,2.4)),('F2_f049','0269','F2',(18.5,33,-1.,.8)),('F2_f049','0267','F2',(18.5,33,-1.,.8)),('F1_f064','0234','F1',(56,66,-1.2,.6)),('F1_f064','0233','F1',(56,67.5,-1.2,.6))):
        a,ma=vid(v_); p,mp=photo(ph_,L); x,y=pairs(a,ma,p,mp,box); n=min(len(x),9000); k=np.random.default_rng(1).choice(len(x),n,replace=False); X1.append(x[k]); Y1.append(y[k]); print(v_,ph_,box,'pairs',len(x),'video',np.median(x,0).round(3),'photo',np.median(y,0).round(3))
    K,r=fit(np.concatenate(X1),np.concatenate(Y1)); np.savez(S+'tone.npz',K=K)
    for x,y in zip(X1,Y1): z=apply(x,K); print('left over (stops, b g r)',np.log2(z/y).mean(0).round(3),'spread',np.median(np.abs(np.log2(z/y)),0).round(3))

# the hill's distance for every pixel of the panorama: the depth model's shape (narrow pieces, one factor each), held by all that is measured: the first scene's points, the second one's on the crest, and the elevation data moved up or down to fit both the points and the skyline, on sand; between them the correction runs smoothly, but not across the edges of what stands in front
import sys; sys.path.insert(0,sys.argv[1]); from liftlib import *; from tielib import crest,top
import scipy.sparse as sp; from scipy.sparse.linalg import cg; from scipy.ndimage import binary_dilation, uniform_filter
S=sys.argv[1]; C=T['C'].astype(float); y=np.log(np.maximum(MZ,1e-3)); have=(MZ>0)&~sky
# A the shape
num,den=np.zeros((H2,W2)),np.zeros((H2,W2)); ks={}
for n in sorted(R):
    if n[0]!='n': continue
    r=R[n]; m=have&(r['w']>.05); ks[n]=np.median((y-r['x'])[m])
for _ in range(60):          # the pieces' factors: as measured, and alike where they overlap
    for n in ks:
        a=[]; w=[]; m=have&(R[n]['w']>.05); a.append(np.median((y-R[n]['x'])[m])); w.append(1.)
        for q in ks:
            if q!=n:
                o=(R[n]['w']>.05)&(R[q]['w']>.05)&~sky
                if o.sum()>2000: a.append(np.median((R[q]['x']-R[n]['x'])[o][::17])+ks[q]); w.append(1.)
        ks[n]=np.average(a,weights=w)
for n in ks: r=R[n]; num+=np.where(r['w']>0,(np.nan_to_num(r['x'])+ks[n])*r['w']**2,0); den+=r['w']**2
x=np.where(den>0,num/np.maximum(den,1e-9),np.nan); print('pieces, factor (log):',{n:round(float(v),2) for n,v in ks.items()})
# B the elevation data, put right
V=np.load('env2/pirca2-09-b/votes.npz'); rv,dem=V['r'],V['dem'].astype(float)
def at(x_,y_):
    q=(np.log(np.maximum(np.hypot(x_,y_),rv[0])/rv[0])/np.log(rv[1]/rv[0])).clip(0,len(rv)-1.001); a=(np.arctan2(x_,y_)%(2*np.pi))/(2*np.pi)*dem.shape[1]; i,j=q.astype(int),a.astype(int)%dem.shape[1]; j1=(j+1)%dem.shape[1]; f,g=q-i,a-a.astype(int); return (dem[i,j]*(1-g)+dem[i,j1]*g)*(1-f)+(dem[i+1,j]*(1-g)+dem[i+1,j1]*g)*f
w_=np.load('shore/pirca2-09-b/w.npz'); p=w_['p'].astype(float); half,cell=200,2.; N=int(2*half/cell); gx,gy=np.meshgrid((np.arange(N)+.5)*cell-half,(np.arange(N)+.5)*cell-half); G0=at(gx,gy)
def cells(p,share):
    i,j=((p[:,1]+half)/cell).astype(int),((p[:,0]+half)/cell).astype(int); ok=(i>=0)&(j>=0)&(i<N)&(j<N); k=(i*N+j)[ok]; z=p[ok,2]; o=np.lexsort((z,k)); u,s,c=np.unique(k[o],return_index=True,return_counts=True); f=np.full(N*N,np.nan); f[u[c>5]]=z[o][(s+(c*share).astype(int))[c>5]]; return f.reshape(N,N)
D1=cells(p,.35)-G0; e2,r2,b2=crest(np.load(S+'/tie.npz')['q'])
def spread(D,W):          # carried on between and past what is known: near it as it is, farther its broad average
    o=np.zeros((N,N)); got=np.zeros((N,N)); k=np.isfinite(D)
    for s in (1.2,3,7,15,30): g=lambda m:gaussian_filter(m,s,mode='nearest'); n=g(np.where(k,W,0)); f=g(np.where(k,D*W,0))/np.maximum(n,1e-9); a=np.clip(n/.12,0,1)*(1-got); o+=a*f; got+=a
    return np.where(got>0,o/np.maximum(got,1e-9),0)
W1=np.isfinite(D1).astype(float); Dn=D1.copy(); Wn=W1.copy(); d=np.arange(12,190,.5); im=cv2.imread(S+'/true.png'); im2=cv2.resize(im,(W2,H2),interpolation=cv2.INTER_AREA).astype(float); lum=im2@[.11,.59,.3]; warm=im2[...,2]-im2[...,0]
sand=(uniform_filter(((lum>105)&(warm>18)).astype(float),9)>.6)&~sky; rock=(uniform_filter((lum<95).astype(float),13)>.55)&~sky
lift_=lambda D,x_,y_:cv2.remap(D.astype(np.float32),((x_+half)/cell-.5).astype(np.float32),((y_+half)/cell-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
sk=[]
for it in range(5):
    F=spread(Dn,Wn); Dn=D1.copy(); Wn=W1.copy(); sk=[]
    for bb in np.arange(340,480,.5):
        b1=bb%360; t=np.median(top[int(b1*ppd2)-3 if b1>.3 else 0:int(b1*ppd2)+4]); c0=int(b1*ppd2); y0=int((e1-t)*ppd2)
        if rock[y0+2:y0+14,c0].mean()>.5: continue          # (only where the skyline is ground)
        X,Y=C[0]+d*np.sin(np.radians(b1)),C[1]+d*np.cos(np.radians(b1)); z=at(X,Y)+lift_(F,X[None],Y[None])[0]; a=(z-C[2])/d; k=a[d>30].argmax()+(d<=30).sum(); need=C[2]+d[k]*math.tan(math.radians(t))-z[k]; i,j=int((Y[k]+half)/cell),int((X[k]+half)/cell); v=F[i,j]+need; Dn[i-1:i+2,j-1:j+2]=v; Wn[i-1:i+2,j-1:j+2]=3; sk.append((b1,d[k],need,v))
F=spread(Dn,Wn); sk=np.array(sk); print('skyline on ground, bearing: how far, and how much over the elevation data:','; '.join(f'{a:.0f}: {q:.0f} m {v:+.1f}' for a,q,n,v in sk[::14]),'| left over %.2f m'%np.median(np.abs(sk[:,2])))
# C where each line of sight meets it
tS=np.zeros((H2,W2),np.float32); inc=np.zeros((H2,W2),np.float32); el=np.tan(np.radians(e1-(np.arange(H2)+.5)/ppd2)); d=np.arange(10,260,.4)
for c0 in range(W2):
    b1=np.radians((c0+.5)/ppd2); X,Y=C[0]+d*np.sin(b1),C[1]+d*np.cos(b1); z=at(X,Y)+lift_(F,X[None],Y[None])[0]; a=(z-C[2])/d; m=np.maximum.accumulate(a); k=np.searchsorted(m,el); ok=k<len(d); k=np.minimum(k,len(d)-1); tS[:,c0]=np.where(ok,d[k]*np.sqrt(1+el**2),0); s=np.gradient(z,d); inc[:,c0]=np.where(ok,np.maximum(s[k]-el,.02)/(1+el**2),0)
# D, E the correction
step=2; pick=lambda m:m[::step,::step]; cols=np.r_[np.arange(int(330*ppd2),W2),np.arange(0,int(212*ppd2))]; take=lambda m:pick(m[:,cols]); xs=take(x); ys=take(y); hv=take(have)&np.isfinite(xs); tt=take(tS); sd=take(sand); ic=take(inc); sy=take(sky)|~np.isfinite(xs); hh,ww=xs.shape; bs=((cols[::step]+.5)/ppd2)
w=np.zeros((hh,ww)); r=np.zeros((hh,ww)); w[hv]=10; r[hv]=(ys-xs)[hv]; far=~binary_dilation(hv,iterations=3)
sg=.8/np.maximum(ic,.02)/np.maximum(tt,1); k=far&~sy&sd&(tt>0); w[k]=np.minimum((.05/np.maximum(sg,.02))**2,1)[k]*.25; r[k]=(np.log(np.maximum(tt,1))-xs)[k]          # (sand: .8 m of doubt in height, over the angle at which the ground is seen)
nc=0
for i,bb in enumerate(bs):          # the crest as the second scene measured it
    j=int((bb-126)/.25)
    if 126<=bb<157 and np.isfinite(e2[j]):
        t=np.median(top[int(bb*ppd2)-2:int(bb*ppd2)+3]); near=np.isfinite(e2[max(j-3,0):j+4])&(np.abs(e2[max(j-3,0):j+4]-t)<.6)
        if near.sum()>=2: q=np.median(r2[max(j-3,0):j+4][near]); y0=int((e1-t)*ppd2/step)+1; w[y0:y0+3,i]=3; r[y0:y0+3,i]=np.log(q/math.cos(math.radians(t)))-xs[y0:y0+3,i]; nc+=1
print(f'{hv.sum()} cells measured, {k.sum()} by the elevation data, {nc} columns of the crest'); w[sy]=0; idx=np.arange(hh*ww).reshape(hh,ww); lam=60.
def edges(a,b_,m): g=lam/(1+(np.abs(xs.ravel()[a]-xs.ravel()[b_])/.05)**2); g=np.where(m,g,0); return a,b_,np.nan_to_num(g)
Eh=edges(idx[:,:-1].ravel(),idx[:,1:].ravel(),~(sy[:,:-1]|sy[:,1:]).ravel()); Ev=edges(idx[:-1].ravel(),idx[1:].ravel(),~(sy[:-1]|sy[1:]).ravel()); a=np.r_[Eh[0],Ev[0]]; b_=np.r_[Eh[1],Ev[1]]; g=np.r_[Eh[2],Ev[2]]; n=hh*ww; A=sp.coo_matrix((np.r_[-g,-g],(np.r_[a,b_],np.r_[b_,a])),(n,n)).tocsr(); dg=np.bincount(a,g,n)+np.bincount(b_,g,n)+w.ravel()+1e-4; A=A+sp.diags(dg); M=sp.diags(1/dg); x0=np.full(n,np.median(r[w>0])); s_,info=cg(A,np.nan_to_num(w*r).ravel()+1e-4*x0,x0=x0,M=M,rtol=1e-6,maxiter=4000); rho=s_.reshape(hh,ww)
big=cv2.resize(rho.astype(np.float32),(len(cols),H2),interpolation=cv2.INTER_LINEAR); Yf=np.full((H2,W2),np.nan); Yf[:,cols]=x[:,cols]+big; Yf[sky]=np.nan; full=np.exp(Yf)
print('bearing, height: distance | measured | elevation data put right'); 
for b1 in (5,20,40,60,80,95,105,112,120,130,140,150,160,170):
    c0=int(b1*ppd2); s=[]
    for e_ in np.arange(17,-3,-1.):
        y0=int((e1-e_)*ppd2)
        if not np.isfinite(full[y0,c0]): continue
        s.append(f'{e_:.0f}: {full[y0,c0]:.0f}|{MZ[y0,c0]:.0f}|{tS[y0,c0]:.0f}')
    print(b1,'; '.join(s[:14]))
np.savez_compressed(S+'/hill.npz',full=full.astype(np.float32),sky=sky,rho=rho.astype(np.float32),cols=cols,step=step,ppd=ppd2,e0=e0,e1=e1,C=C,factors=json.dumps({n:float(v) for n,v in ks.items()}),F=F,half=half,cell=cell)
bb,ee=np.meshgrid(np.radians((np.arange(W2)+.5)/ppd2),np.radians(e1-(np.arange(H2)+.5)/ppd2)); D=np.stack([np.cos(ee)*np.sin(bb),np.cos(ee)*np.cos(bb),np.sin(ee)],-1); f=cv2.GaussianBlur(np.nan_to_num(full,nan=100).astype(np.float32),(0,0),.8); X=D*f[...,None]; n_=np.cross(np.gradient(X,axis=1),np.gradient(X,axis=0)); n_/=np.linalg.norm(n_,axis=-1,keepdims=True)+1e-9; n_*=np.sign(-(n_*D).sum(-1,keepdims=True)); sh=(n_@np.array([-.5,.35,.79])).clip(0,1); sh=np.where(~np.isfinite(full),0,60+195*sh).astype(np.uint8); c_=cv2.applyColorMap((255*np.clip((np.log(np.nan_to_num(full,nan=1))-np.log(15))/(np.log(200)-np.log(15)),0,1)).astype(np.uint8),cv2.COLORMAP_TURBO); c_[~np.isfinite(full)]=0; q=im2.astype(np.uint8).copy(); q[sand&~have]=(.6*q[sand&~have]+[0,90,0]).astype(np.uint8); o=np.r_[np.arange(int(340*ppd2),W2),np.arange(0,int(180*ppd2))]; cv2.imwrite(S+'/relief2.jpg',np.vstack([q[:,o],np.repeat(sh[:,o,None],3,2),c_[:,o]]),[1,90])

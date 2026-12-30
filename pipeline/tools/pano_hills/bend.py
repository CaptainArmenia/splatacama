# the panorama's distortion, densely: small patches of the measured picture looked up in it; outliers out, smoothed, carried on upward past what is measured. -> bend.npz: for a true direction (bearing, height; 5 a degree), how far off the panorama shows it (deg)
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import align
from scipy.ndimage import gaussian_filter
from concurrent.futures import ThreadPoolExecutor
S=sys.argv[1]; P=align.P; ppd,e0,e1,W,H=align.ppd,align.e0,align.e1,align.W,align.H; Z,G=align.draw(P.C); im=align.lum(P.look(rays(0,360,e0,e1,ppd),1).astype(np.float32)); have=(Z>0).astype(np.float32); w=cv2.GaussianBlur(have,(0,0),1.); g=cv2.GaussianBlur(align.lum(G)*have,(0,0),1.)/np.maximum(w,.05); full=w>.25; pad=60; im=np.hstack([im[:,-pad:],im,im[:,:pad]]); g=np.hstack([g[:,-pad:],g,g[:,:pad]]); full=np.hstack([full[:,-pad:],full,full[:,:pad]]); s=18
def one(q):
    x,y,n=q
    if y-n-s<0 or y+n+s>H: return None
    t,k=g[y-n:y+n,x-n:x+n],full[y-n:y+n,x-n:x+n]
    if k.mean()<.8 or t[k].std()<8: return None
    t=np.where(k,t,t[k].mean()).astype(np.float32); c=cv2.matchTemplate(im[y-n-s:y+n+s,x-n-s:x+n+s],t,cv2.TM_CCOEFF_NORMED); _,v,_,(px,py)=cv2.minMaxLoc(c)
    if v<.6 or not 0<px<2*s or not 0<py<2*s: return None
    f=lambda a,b,d:0 if abs(a-2*b+d)<1e-9 else .5*(a-d)/(a-2*b+d); return x-pad,y,px-s+f(*c[py,px-1:px+2]),py-s+f(*c[py-1:py+2,px]),v
J=[(x,y,n) for n in (18,30) for y in range(24,H-24,8) for x in range(pad,pad+W,8)]
with ThreadPoolExecutor(8) as ex: L=np.array([r for r in ex.map(one,J,chunksize=200) if r])
print(len(L),'patches'); q=5; hh,ww=(e1-e0)*q,360*q; ix,iy=(L[:,0]/ppd*q).astype(int)%ww,(L[:,1]/ppd*q).astype(int).clip(0,hh-1); du,dv=L[:,2]/ppd,-L[:,3]/ppd
def field(k,sx,sy):
    N=np.zeros((hh,ww)); A,B=N.copy(),N.copy(); wt=L[k,4]**4; np.add.at(N,(iy[k],ix[k]),wt); np.add.at(A,(iy[k],ix[k]),wt*du[k]); np.add.at(B,(iy[k],ix[k]),wt*dv[k]); g_=lambda m:gaussian_filter(m,(sy*q,sx*q),mode=('nearest','wrap')); n=g_(N); return g_(A)/np.maximum(n,1e-12),g_(B)/np.maximum(n,1e-12),n
keep=np.ones(len(L),bool)
for r in range(4):          # against the neighbours' own field; what is far from it goes
    a,b,n=field(keep,1.5,1.5); d=np.hypot(du-a[iy,ix],dv-b[iy,ix]); keep=d<max(.09,2.5*np.median(d[keep]))
print('kept %d; off their neighbours: half within %.3f deg, nine of ten within %.3f'%(keep.sum(),np.median(d[keep]),np.percentile(d[keep],90)))
rng=np.random.default_rng(0); blk=rng.random((40,360//3))<.5; half=blk[(iy//(3*q)),(ix//(3*q))%120]; a,b,n=field(keep&half,1,1.5); t=keep&~half&(n[iy,ix]>1e-4); d=np.hypot(du-a[iy,ix],dv-b[iy,ix])[t]; print('checked on blocks left out: half within %.3f deg, nine of ten within %.3f'%(np.median(d),np.percentile(d,90)))
a,b,n=field(keep,.8,1.2); N=np.zeros((hh,ww)); np.add.at(N,(iy[keep],ix[keep]),1); near=gaussian_filter(N,(1*q,.8*q),mode=('nearest','wrap'))>.02
# above the measured part: the shift goes on as it is over its last three degrees, the up shift growing by what it grows there (1.5% of the height at most)
top=np.where(near.any(0),near.argmax(0),-1); U,V=a.copy(),b.copy()
for x in range(ww):
    if top[x]<0: continue
    y=top[x]; U[:y,x]=a[y:y+3*q,x].mean(); V[:y,x]=b[y:y+3*q,x].mean()
bad=np.repeat((top<0)[None],hh,0); w_=gaussian_filter((~bad).astype(float),(0,4*q),mode='wrap'); 
for m in (U,V): m[bad]=(gaussian_filter(np.where(bad,0,m),(0,4*q),mode='wrap')/np.maximum(w_,1e-6))[bad]
sm=lambda m:gaussian_filter(m,(1.0*q,.6*q),mode=('nearest','wrap')); U,V=sm(U),sm(V); np.savez(S+'/bend.npz',across=U,up=V,q=q,e0=e0,e1=e1,top=e1-(top+.5)/q)
print('by bearing, at the upper edge of what is measured: across / up / that edge (deg)'); print('  '.join(f'{c}:{U[max(top[c*q],0),c*q]:+.2f}/{V[max(top[c*q],0),c*q]:+.2f}/{(e1-top[c*q]/q) if top[c*q]>=0 else float("nan"):.0f}' for c in range(0,360,10)))

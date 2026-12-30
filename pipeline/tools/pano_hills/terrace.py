# the ground behind the bank's lip: one smooth slope from the lip to what the photo shows of it farther up (shape.py's had flat stretches and steps there: hidden from the photo's place, plain to see from above and from behind), and the roof of the overhang, which no photo shows.   terrace.py <hill dir>   (after shape.py and top.py). Changes P in shape.npz (the first one stays there as P0) and writes lip.npz
import sys; sys.path.insert(0,sys.argv[1]); from top import *; from scipy.ndimage import median_filter, gaussian_filter1d
S=sys.argv[1]; ppd=24; z=dict(np.load(S+'/shape.npz')); C=z['C'].astype(float); P=(z['P0'] if 'P0' in z else z['P']).astype(float); Q=z['Q0'] if 'Q0' in z else z['Q']; Qr=z['Qr0'] if 'Qr0' in z else z['Qr']; W,ND=P.shape; D0,DS=float(z['D0']),float(z['DS']); bg=(np.arange(W)+.5)/ppd; dd=D0+(np.arange(ND)+.5)*DS; kind=Q&3; rock=(Q>=4)&(bg>96)[:,None]&(bg<330)[:,None]; T=(bg>336)|(bg<116)          # (nearer the north the bank's own earth was marked like rock)
xx=C[0]+dd[None]*np.sin(np.radians(bg))[:,None]; yy=C[1]+dd[None]*np.cos(np.radians(bg))[:,None]
# the lip: where the scene seen from above jumps up from the floor before the bank
t=np.load(S+'/top.npz'); on=t['a']>150; h=np.where(on,t['z'],np.nan).astype(np.float32); H_,W_=h.shape; rr=np.arange(12,40,.05); X=C[0]+rr[None]*np.sin(np.radians(bg))[:,None]; Y=C[1]+rr[None]*np.cos(np.radians(bg))[:,None]; hh=h[((Y1-Y)/PX).astype(int).clip(0,H_-1),((X-X0)/PX).astype(int).clip(0,W_-1)]; k=20; up=np.full(hh.shape,np.nan)
hm=median_filter(np.nan_to_num(hh,nan=-99),(9,3)); hm[hm<-50]=np.nan; up[:,:-k]=np.fmax.reduce([hm[:,k//2:-k//2 or None],hm[:,k:]])-hm[:,:-k]; ed=np.full(W,np.nan); zl=np.full(W,np.nan)
for c in np.flatnonzero((bg>29)&(bg<108.5)):
    i=np.flatnonzero(up[c]>.9)
    if not len(i): continue
    s0=max(np.split(i,np.flatnonzero(np.diff(i)>3)+1),key=lambda s:np.nanmax(up[c][s]))[0]          # (the highest jump: what floats before the bank jumps less)
    dj=np.diff(np.nan_to_num(hm[c,s0:min(s0+k+6,hm.shape[1])],nan=-99)).clip(-9,9); j=s0+int(dj.argmax()); ed[c]=rr[min(j+1,len(rr)-1)]; w_=hm[c,j+1:j+1+24]; zl[c]=np.nanpercentile(w_,92) if np.isfinite(w_).any() else np.nan
ok=np.isfinite(ed)&np.isfinite(zl); i_=np.arange(W); from scipy.ndimage import median_filter as mf; run=(bg>29.7)&(bg<107); e2=np.interp(i_,i_[ok],ed[ok]); z2=np.interp(i_,i_[ok],zl[ok]); e2=gaussian_filter1d(mf(e2,61),8); z2=gaussian_filter1d(mf(z2,61),10); has=run&(mf(ok.astype(np.uint8),61)>0); print('the lip, bearing: distance, height:',[(int(b_),round(float(e2[int(b_*ppd)]),1),round(float(z2[int(b_*ppd)]),1)) for b_ in (30,32,36,44,52,60,68,76,84,92,96,98,100,104,106)]); print(f'found in {has.sum()/max(run.sum(),1):.0%} of the bearings')
# what is known: ground the photo shows (well behind the lip), the lip itself, the measured slope left and right
G=.25; gx0,gx1,gy0,gy1=-40.,100.,-45.,100.; nx,ny=int((gx1-gx0)/G),int((gy1-gy0)/G); A=np.zeros((9,ny,nx))
def put(x,y,z_,w):
    j,i=((x-gx0)/G).astype(int),((y-gy0)/G).astype(int); m=(i>=0)&(j>=0)&(i<ny)&(j<nx)&np.isfinite(z_); x,y,z_,w,i,j=(np.broadcast_to(v,m.shape)[m] for v in (x,y,z_,w,i,j))
    for n_,v in enumerate((1.,x,y,x*x,x*y,y*y,z_,x*z_,y*z_)): np.add.at(A[n_],(i,j),w*v)
beyond=np.where(has,e2+1.5,0.)[:,None]; see=T[:,None]&(kind==1)&~rock&np.isfinite(P)&(dd[None]>np.maximum(beyond,8.5))&(dd[None]<95); far=np.clip((dd[None]-beyond-2)/8,.06,1)*np.where(has[:,None],1,1); put(xx[see],yy[see],P[see],(far*dd[None]*DS*2*np.pi/W)[see]); print(f'{see.sum():,} cells of ground the photo shows')
c_=np.flatnonzero(has)[::2]; put(C[0]+(e2[c_]+.35)*np.sin(np.radians(bg[c_])),C[1]+(e2[c_]+.35)*np.cos(np.radians(bg[c_])),z2[c_]-.06,np.full(len(c_),.5))
def fit(sig):          # through all of it, a plane at each place from what lies round about
    g=lambda v:gaussian_filter(v,sig/G,truncate=3.5); M=[g(v) for v in A]; w,x,y,xx_,xy,yy_,z_,xz,yz=M; mx,my,mz=x/(w+1e-9),y/(w+1e-9),z_/(w+1e-9); a,b_,d=xx_/(w+1e-9)-mx*mx,xy/(w+1e-9)-mx*my,yy_/(w+1e-9)-my*my; p,q=xz/(w+1e-9)-mx*mz,yz/(w+1e-9)-my*mz; lam=.02*sig**2; a,d=a+lam,d+lam; det=a*d-b_*b_; sx,sy=(p*d-q*b_)/det,(q*a-p*b_)/det; gx=gx0+(np.arange(nx)+.5)*G; gy=(gy0+(np.arange(ny)+.5)*G)[:,None]; return mz+sx.clip(-.6,.6)*(gx-mx)+sy.clip(-.6,.6)*(gy-my),w
Zs,got=None,None
for sig,least in ((1.2,.05),(2.5,.04),(5.,.01),(10.,1e-4)):
    v,w=fit(sig); w=np.clip(w/least,0,1)
    if Zs is None: Zs,got=v*w,w
    else: Zs+=v*w*(1-got); got=got+w*(1-got)
Zs/=np.maximum(got,1e-6); Zs=gaussian_filter(Zs,2.)
near=distance_transform_edt(A[0]<1e-6)*G; Zs-=.28*(1-np.exp(-np.maximum(near-.6,0)/2.2))          # (hidden from the photo's place, so a little under its line of sight)
lin=lambda M,x,y:cv2.remap(M.astype(np.float32),((x-gx0)/G-.5).astype(np.float32),((y-gy0)/G-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); Zn=lin(Zs,xx,yy)
turn=np.clip(np.minimum((bg-336)%360,(116-bg)%360)/5,0,1); turn=np.where(T,turn,0); over=np.where(has,e2+.3,np.nan); lo_=np.where(has,1.,np.clip(1-np.abs(np.where(bg<29.7,29.7-bg,np.where(bg<180,bg-107,360-bg+29.7)))/8,0,1)); wt=turn[:,None]*np.clip((92-dd[None])/15,0,1)*(~rock)*(kind!=2)*np.isfinite(P)*(dd[None]>=np.where(has,e2+.3,30.)[:,None]); wt=np.minimum(wt,gaussian_filter(wt.astype(np.float32),(3,2),mode=('wrap','nearest'))*1.)
Pn=np.where(wt>0,P*(1-wt)+Zn*wt,P); before=np.where(has[:,None]&(dd[None]<(e2+.3)[:,None])&(dd[None]>(e2-3)[:,None])&(P>(z2-1.2)[:,None]),1,0)>0; print(f'moved by {np.percentile((Pn-P)[wt>.5],[1,25,50,75,99]).round(2)} m; {before.sum()} terrace cells before the lip')
free=(((bg>336)|(bg<96))[:,None])&(dd[None]>np.where(has,e2-.5,30.)[:,None]); z.update(Q0=Q,Qr0=Qr,Q=np.where(free,Q&3,Q).astype(Q.dtype),Qr=Qr&~free); z.update(P0=P.astype(np.float32),P=Pn.astype(np.float32),wt=wt.astype(np.float32)); np.savez_compressed(S+'/shape.npz',**z); np.savez(S+'/lip.npz',bg=bg,edge=np.where(has,e2,np.nan),top=np.where(has,z2,np.nan),Zs=Zs.astype(np.float32),G=G,x0=gx0,y0=gy0)

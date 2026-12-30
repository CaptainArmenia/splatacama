"""monotie.py <work> <mono dir> <name> <turned set> <known points .npz> [cut]   distance for every pixel of one fine picture: the depth model's shape, tied to all that is measured and faces this camera. Writes <name>_fit.npz (dist along the ray, meas) and <name>_fit.jpg"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; from scipy.ndimage import gaussian_filter,map_coordinates
W0,M,n,D,wf=sys.argv[1:6]; q=np.load(f'{M}/{n}.npz'); R,C,f,ok,sky=q['R'],q['C'],float(q['f']),q['ok'],q['sky']; im=cv2.imread(f'{M}/{n}.png'); H,W=ok.shape; z=np.load(f'{M}/{n}_d.npz'); mono=z[next(k for k in z.files if k.startswith('d0_'))].astype(np.float32); b=z['b0']; land=ok&~sky
x0,y0,x1,y1=b[0]*W,b[1]*H,b[2]*W,b[3]*H; X,Y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); mm=cv2.remap(mono,((X-x0)/(x1-x0)*mono.shape[1]-.5).astype(np.float32),((Y-y0)/(y1-y0)*mono.shape[0]-.5).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); inside=(Y>y0)&(Y<y1); ray=np.stack([(X-W/2)/f,(Y-H/2)/f,np.ones_like(X)],-1); rl=np.linalg.norm(ray,axis=-1); mm=mm*rl          # (the model gives depth along the axis; here everything is along the ray)
# what is measured and faces this camera
c=np.load(D+'/cameras.npz',allow_pickle=True); o_=np.load(D+'/ok.npz'); F2,W2,H2=float(c['F']),int(c['W']),int(c['H']); X2,Y2=np.meshgrid((np.arange(W2)+.5-W2/2)/F2,(np.arange(H2)+.5-H2/2)/F2); P_,N_,S_=[],[],[]
for i,nn in enumerate(c['names']):
    v=np.load(f'{D}/b/{nn}.npz'); d,co=v['depth'].astype(np.float32),v['cost']; k3=np.ones((3,3)); lo,hi=cv2.erode(d,k3),cv2.dilate(d,k3); g=(d>25)&(lo>0)&(co<float(os.environ.get("COST","58")))&(np.unpackbits(o_['ok'][i],axis=-1)>0)&~(np.unpackbits(o_['sky'][i],axis=-1)>0)&(hi-lo<.04*d)
    if g.sum()<300: continue
    P=np.stack([X2*d,Y2*d,d],-1).astype(np.float64)@c['R'][i]+c['C'][i]; gx,gy=cv2.Sobel(cv2.GaussianBlur(P,(0,0),1.5),cv2.CV_64F,1,0,ksize=3),cv2.Sobel(cv2.GaussianBlur(P,(0,0),1.5),cv2.CV_64F,0,1,ksize=3); nr=np.cross(gx,gy); nr/=np.linalg.norm(nr,axis=-1,keepdims=True)+1e-12; nr*=np.sign(((c['C'][i]-P)*nr).sum(-1,keepdims=True)); same=np.linalg.norm(c['C'][i]-C)<.5; PP=P[g]; a1_=PP-C; a2_=PP-c['C'][i]; an=np.degrees(np.arccos(np.clip((a1_*a2_).sum(1)/np.linalg.norm(a1_,axis=1)/np.linalg.norm(a2_,axis=1),-1,1))); P_.append(PP); N_.append(nr[g]); S_.append((3. if same else 1.)*(np.exp(-(an/14)**2)+.02)*np.where(co[g]<45,1.,.6))
for nn in filter(None,os.environ.get('EXTRA','').split(',')):          # the surface another fine picture was given already, at half weight, where that lies near something measured
    e_=np.load(f'{M}/{nn}.npz'); v=np.load(f'{M}/{nn}_fit.npz'); d=v['dist']; h_,w_=d.shape; xx,yy=np.meshgrid((np.arange(w_)+.5-w_/2)/float(e_['f']),(np.arange(h_)+.5-h_/2)/float(e_['f'])); r_=np.stack([xx,yy,np.ones_like(xx)],-1); r_/=np.linalg.norm(r_,axis=-1,keepdims=True); P=(r_*d[...,None])@e_['R']+e_['C']; k3=np.ones((3,3)); g=e_['ok']&~e_['sky']&(d>27)&(cv2.dilate(d,k3)-cv2.erode(d,k3)<.03*d); g[::2]=False; g[:,::2]=False; B_=cv2.GaussianBlur(P,(0,0),1.5); nr=np.cross(cv2.Sobel(B_,cv2.CV_64F,1,0,ksize=3),cv2.Sobel(B_,cv2.CV_64F,0,1,ksize=3)); nr/=np.linalg.norm(nr,axis=-1,keepdims=True)+1e-12; nr*=np.sign(((e_['C']-P)*nr).sum(-1,keepdims=True)); P_.append(P[g]); N_.append(nr[g]); S_.append(np.where(v['free'][g]<16,.5,.12)); print('with',g.sum(),'places of',nn)
w=np.load(wf); g=w['firm']; P_.append(w['p'][g].astype(float)); N_.append(w['n'][g].astype(float)); S_.append(np.ones(g.sum())); P,N,S=np.concatenate(P_),np.concatenate(N_),np.concatenate(S_); v=C-P; r=np.linalg.norm(v,axis=1); face=(v*N).sum(1)/r; x=(P-C)@R.T; k=(x[:,2]>4)&(face>.06); x,r,S=x[k],r[k],S[k]; u,t=x[:,0]/x[:,2]*f+W/2,x[:,1]/x[:,2]*f+H/2; k=(u>0)&(t>0)&(u<W)&(t<H); u,t,r,S=u[k],t[k],r[k],S[k]; g=4; gh,gw=H//g+1,W//g+1; cu,ct=(u/g).astype(int),(t/g).astype(int); bn=(np.log(r)/.015).astype(np.int64); key=((ct*gw+cu).astype(np.int64)<<16)|bn; uk,iv=np.unique(key,return_inverse=True); iv=iv.ravel(); W1=np.bincount(iv,S); W2=np.bincount(iv,S*np.log(r)); W3=W1.copy(); Wl=W2.copy()          # each cell goes by a vote over the distances measured in it
for s_ in (-1,1):
    j=np.searchsorted(uk,uk+s_).clip(0,len(uk)-1); hit_=uk[j]==uk+s_; W3[hit_]+=W1[j[hit_]]; Wl[hit_]+=W2[j[hit_]]
cell=uk>>16; o=np.lexsort((-W3,cell)); first_=np.r_[True,np.diff(cell[o])>0]; pick=o[first_]; A,B=np.zeros((gh,gw)),np.zeros((gh,gw)); tot=np.bincount(cell.astype(int),W1,minlength=gh*gw); sel=(W3[pick]>.15)&(W3[pick]>.4*tot[cell[pick]]); pick=pick[sel]; A[cell[pick]//gw,cell[pick]%gw]=Wl[pick]; B[cell[pick]//gw,cell[pick]%gw]=W3[pick]
cy,cx=np.nonzero(B>0); L=A[cy,cx]/B[cy,cx]; wt=np.minimum(B[cy,cx],4.)/4; px,py=(cx*g+g//2).clip(0,W-1),(cy*g+g//2).clip(0,H-1); k=land[py,px]&inside[py,px]; L,wt,px,py=L[k],wt[k],px[k],py[k]; print(f'{n}: {len(L)} cells of {g} px measured, of {int((land&inside).sum()/g/g)} with land')
import numba as nb
@nb.njit(cache=True)
def geo(D,cost):          # how far to the nearest seed, along the picture, edges being hard to cross
    h,w=D.shape
    for it in range(6):
        ch=0.
        for y in range(h):
            for x in range(w):
                v=D[y,x]
                if y>0: v=min(v,D[y-1,x]+cost[y,x]); v=min(v,D[y-1,x-1]+1.4*cost[y,x]) if x>0 else v; v=min(v,D[y-1,x+1]+1.4*cost[y,x]) if x<w-1 else v
                if x>0: v=min(v,D[y,x-1]+cost[y,x])
                ch=max(ch,D[y,x]-v) if D[y,x]<1e8 else 1.; D[y,x]=v
        for y in range(h-1,-1,-1):
            for x in range(w-1,-1,-1):
                v=D[y,x]
                if y<h-1: v=min(v,D[y+1,x]+cost[y,x]); v=min(v,D[y+1,x-1]+1.4*cost[y,x]) if x>0 else v; v=min(v,D[y+1,x+1]+1.4*cost[y,x]) if x<w-1 else v
                if x<w-1: v=min(v,D[y,x+1]+cost[y,x])
                D[y,x]=v
    return D
SPLIT=[float(v) for v in os.environ.get('SPLIT','85').split(',')]; kind=np.searchsorted(SPLIT,np.exp(L)); nk=len(SPLIT)+1
# a cell alone among others of another layer is a slip, or lies behind what is seen
from scipy.spatial import cKDTree
tr=cKDTree(np.c_[px,py]); dn,nn=tr.query(np.c_[px,py],k=25,distance_upper_bound=26); okn=np.isfinite(dn); same=((kind[np.minimum(nn,len(kind)-1)]==kind[:,None])&okn).sum(1)/np.maximum(okn.sum(1),1); firm=same>.62; print(f'layers at {SPLIT} m:',np.bincount(kind,minlength=nk).tolist(),'cells;',(~firm).sum(),'stand among others: not used')
g8=cv2.createCLAHE(3.,(8,8)).apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)); hw,hh=W//2,H//2; gs=cv2.GaussianBlur(cv2.resize(g8,(hw,hh),interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),1.); ml=cv2.resize(np.log(np.maximum(mm,1e-3)).astype(np.float32),(hw,hh),interpolation=cv2.INTER_AREA); gr=lambda v:np.hypot(cv2.Sobel(v,cv2.CV_32F,1,0,ksize=3)/8,cv2.Sobel(v,cv2.CV_32F,0,1,ksize=3)/8); cost=(1+.35*gr(gs)+float(os.environ.get('EDGE','1200'))*gr(ml)).astype(np.float64); lo_=cv2.resize((land&inside).astype(np.uint8),(hw,hh),interpolation=cv2.INTER_NEAREST)>0; cost[~lo_]=400
far=[]
for k in range(nk): D_=np.full((hh,hw),1e9); m=firm&(kind==k); D_[(py[m]//2).clip(0,hh-1),(px[m]//2).clip(0,hw-1)]=0; far.append(geo(D_,cost) if m.any() else D_)
lab=np.argmin(far,0).astype(np.uint8); lab=cv2.medianBlur(lab,9)
for it in range(2):          # small islands of one layer in another: slips in the dark
    for k in range(nk):
        nc,cc,st_,_=cv2.connectedComponentsWithStats((lab==k).astype(np.uint8),connectivity=4)
        for j in range(1,nc):
            if st_[j,4]<.012*lo_.sum():
                m=(cc==j).astype(np.uint8); rim=(cv2.dilate(m,np.ones((5,5),np.uint8))>0)&(m==0)&lo_
                if rim.sum()>10: lab[m>0]=np.bincount(lab[rim],minlength=nk).argmax()
lab=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST)
if os.path.exists(M+'/hand.json') and n in json.load(open(M+'/hand.json')):          # borders set by eye, where the dark gives nothing to go by
    q_=json.load(open(M+'/hand.json'))[n]; bx=q_['box']; m_=np.zeros((H,W),np.uint8); cv2.fillPoly(m_,[np.array(q_['far'],np.int32)],1); lab[bx[1]:bx[3],bx[0]:bx[2]]=m_[bx[1]:bx[3],bx[0]:bx[2]]
bm=mm[py,px]; y=np.exp(L); fit=np.zeros((H,W),np.float32); used=np.zeros(len(L),bool); CX,CD=12,.03; errs=[]
for k in range(nk):
    s_=firm&(kind==k)&(lab[py,px]==k); where_=lab==k
    if s_.sum()<60: fit[where_]=(np.median(y[s_]) if s_.any() else 60.); continue
    AA=np.stack([bm[s_],np.ones(s_.sum())],1); yy=y[s_]; w0=wt[s_]; wl=w0/yy**2
    for _ in range(30): c_=np.linalg.solve((AA*wl[:,None]).T@AA+np.diag([1e-9,1e-9]),(AA*wl[:,None]).T@yy); e=np.abs(AA@c_/yy-1); wl=w0/yy**2/np.maximum(e,.02)
    if c_[0]<=0: c_=np.array([0.,np.median(yy)])          # (no shape to be had from the model there)
    lo,hi=np.percentile(yy,[.5,99.5]); base=np.log(np.clip(mm*c_[0]+c_[1],.8*lo,1.25*hi)).astype(np.float32); print(f'layer {k}: {s_.sum()} cells, {lo:.0f}-{hi:.0f} m; distance = {c_[0]:.2f} x model + {c_[1]:.1f}; off by (half, nine of ten) {np.percentile(e,[50,90]).round(3)}')
    sel=where_&land&inside; gb=min(base[sel].min(),base[py[s_],px[s_]].min()); sh=(H//CX+3,W//CX+3,int((max(base[sel].max(),base[py[s_],px[s_]].max())-gb)/CD)+3); at=lambda yy_,xx_,bb:np.stack([yy_/CX+1,xx_/CX+1,((bb-gb)/CD+1).clip(0,sh[2]-1)]); a1=at(py[s_],px[s_],base[py[s_],px[s_]]); Yk,Xk=np.nonzero(where_); a2=at(Yk,Xk,base[where_]); lr=L[s_]-base[py[s_],px[s_]]; good=np.ones(len(lr),bool)
    def spread(val,gk,sx,sd,where):
        G,Q=np.zeros(sh),np.zeros(sh); i=tuple(np.round(a1[:,gk]).astype(int).clip(0,np.array(sh)[:,None]-1)); np.add.at(G,i,val[gk]*w0[gk]); np.add.at(Q,i,w0[gk]); G,Q=gaussian_filter(G,(sx,sx,sd)),gaussian_filter(Q,(sx,sx,sd)); return map_coordinates(G/(Q+1e-3*Q.max()),where,order=1,mode='nearest')
    for cut,sx,sd in ((.3,10,6),(.16,6,4),(.09,4,3),(.05,2.5,2)): e_=np.zeros(len(lr)); [e_.__iadd__(spread(lr-e_,good,q1,q2,a1)) for q1,q2 in ((sx*2,sd*1.5),(sx,sd))]; good&=np.abs(lr-e_)<cut
    est1,est2=np.zeros(len(lr)),np.zeros(len(Yk))
    for sx,sd in ((16,8),(8,4),(4,2.5),(2.4,1.8)): r_=lr-est1; est2+=spread(r_,good,sx,sd,a2); est1+=spread(r_,good,sx,sd,a1)
    fit[where_]=np.exp(base[where_]+est2); ix=np.flatnonzero(s_)[good]; used[ix]=True; errs.append(np.abs(np.exp(est1-lr)-1)[good])
good=used; e=np.concatenate(errs); print(f'{good.sum()} used, {len(good)-good.sum()} not; after the fit off by {np.percentile(e,[50,90,99]).round(4)} (shares)')
Pw=(ray/rl[...,None]*fit[...,None])@R+C; dist=cv2.distanceTransform((~(np.bincount(((py[good]//g)*gw+px[good]//g),minlength=gh*gw).reshape(gh,gw)>0)).astype(np.uint8),cv2.DIST_L2,5)*g; dist=cv2.resize(dist,(W,H)); np.savez_compressed(f'{M}/{n}_fit.npz',dist=fit,free=dist.astype(np.float32),layer=lab)
gx,gy=np.gradient(cv2.GaussianBlur(Pw,(0,0),1.),axis=1),np.gradient(cv2.GaussianBlur(Pw,(0,0),1.),axis=0); nr=np.cross(gx,gy); nr/=np.linalg.norm(nr,axis=-1,keepdims=True)+1e-9; nr*=np.sign((nr*(C-Pw)).sum(-1,keepdims=True)); s_=(np.clip(nr@np.array([-.45,-.55,.7]),0,1)*235).astype(np.uint8); s_=cv2.cvtColor(s_,cv2.COLOR_GRAY2BGR); s_[~(land&inside)]=0; hm=cv2.applyColorMap((255*np.clip((np.log(fit)-np.log(25))/(np.log(190)-np.log(25)),0,1)).astype(np.uint8),cv2.COLORMAP_TURBO); hm[~(land&inside)]=0; mk=im.copy(); [cv2.circle(mk,(int(a_),int(b_)),2,(0,220,0) if g_ else (0,0,255),-1) for a_,b_,g_ in zip(px,py,good)]
ed=cv2.morphologyEx(lab,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; im=im.copy(); im[ed&land]=(0,255,255); ys,xs=np.nonzero(land&inside); k=np.s_[ys.min():ys.max(),xs.min():xs.max()]; cv2.imwrite(f'{M}/{n}_fit.jpg',np.vstack([np.hstack([im[k],mk[k]]),np.hstack([hm[k],s_[k]])]),[1,88])

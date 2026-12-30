# where visitors see through the hill: views from where they stand onto it; sight lines that meet its surface (shape.py) without a splat there get fine plain discs on that surface, coloured by the panorama where it shows the place and by the cliff's look or the sand's where not
# holes.py <hill dir> <joined splat> <land version> <out.npz> [views]
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor, near_keep, numba as nb, time
from scipy.ndimage import median_filter, binary_dilation, label
S,src,ver,out=sys.argv[1:5]; NV=int(sys.argv[5]) if len(sys.argv)>5 else 110; t0=time.time(); site='pirca2-09-b'; ppd=24; e1=22; z=np.load(S+'/shape.npz'); C=z['C'].astype(float); P,Q,Qr=z['P'].astype(float),z['Q'],z['Qr']; D0,DS=float(z['D0']),float(z['DS']); W,ND=P.shape; dist=z['dist']; H=dist.shape[0]; im=cv2.imread(S+'/clean.png'); bare=cv2.imread(S+'/bare.png'); land=np.load(S+'/classes.npz')['land']>0; massif=z['massif']>0; nb.set_num_threads(6)
import near_middle; La=near_middle.painted(f'{visitor.WORK}/env2/app',f'pirca2-09_land_{ver}'); g=visitor.load(site,src); L=visitor.limits(site); ST=near_keep.stands(g,NV,L,seed=77,land=La) if NV else []
aim=[np.array([C[0]+q*math.sin(math.radians(b)),C[1]+q*math.cos(math.radians(b)),u]) for b,q,u in ((128,70,12),(150,80,12),(176,70,6))]; CAM=[visitor.camera(np.array(e,float),aim[i%3],900,560) for i,(e,_) in enumerate(ST)]
@nb.njit(parallel=True)
def many(e,c6,o,k,R,t,F,cx,cy,w,h,A,D):
    keep=np.ones(len(e),np.bool_)
    for j in nb.prange(len(R)): i,T_,d,_,_,_=visitor.draw(e,c6,o,k,keep,R[j],t[j],F,cx,cy,w,h,.3,.01); A[j]=1-T_; D[j]=d
@nb.njit(parallel=True)
def meet(A,D,R,t,F,cx,cy,P,Q,C,D0,DS,N,seen):          # which cells of the surface lie open
    W,ND=P.shape; h,w=A.shape[1:]
    for j in nb.prange(len(R)):
        eye=-(R[j].T@t[j])
        for y in range(0,h,1):
            for x in range(0,w,1):
                dx,dy=(x+.5-cx)/F,(y+.5-cy)/F; v=dx*R[j][0]+dy*R[j][1]+R[j][2]; l=np.sqrt((v**2).sum()); v=v/l
                a=A[j,y,x]; mean=D[j,y,x]/max(a,1e-3)*l
                s=6.; c0=-1; i0=-1; s0=0.; hit=False
                while s<170:
                    p0,p1,p2=eye[0]+v[0]*s-C[0],eye[1]+v[1]*s-C[1],eye[2]+v[2]*s; r=np.hypot(p0,p1); i=int((r-D0)/DS); pen=-1.
                    if 0<=i<ND:
                        c=int((np.arctan2(p0,p1)/(2*np.pi)%1)*W)%W
                        if P[c,i]==P[c,i]: pen=P[c,i]-p2
                    if pen>0:
                        if c0<0: c0=c; i0=i; s0=s
                        if pen>.5: hit=True; break          # (clearly under it, not only grazing)
                    else: c0=-1
                    s+=.12
                if not hit or s0<7: continue
                seen[c0,i0]+=1; open_=a<.6
                if open_: N[c0,i0]+=1
R=np.stack([q[0] for q in CAM]); t=np.stack([q[1] for q in CAM]); F,cx,cy=CAM[0][2:5]; A=np.zeros((len(CAM),560,900),np.float32); D=np.zeros_like(A); many(g['enu'],g['cov6'],g['opacity'],g['rgb'],R,t,F,cx,cy,900,560,A,D); print(f'{len(CAM)} views drawn, {time.time()-t0:.0f} s')
N,seen=np.zeros((W,ND),np.int32),np.zeros((W,ND),np.int32); Pm=P.copy(); meet(A,D,R.astype(float),t.astype(float),float(F),float(cx),float(cy),Pm,Q,C,D0,DS,N,seen); bg=(np.arange(W)+.5)/ppd; dd=D0+(np.arange(ND)+.5)*DS; from shore_lib import Land; Lw=Land('env2/app',f'pirca2-09_land_{ver}'); xx,yy=C[0]+dd[None]*np.sin(np.radians(bg))[:,None],C[1]+dd[None]*np.cos(np.radians(bg))[:,None]; gr=np.hypot(xx,yy); gc=((np.degrees(np.arctan2(xx,yy))%360)/360*Lw.cols).astype(int)%Lw.cols; mid=Lw.R[:,gc[W*150//360,0]]; gi=np.searchsorted(Lw.R[:,0],gr).clip(0,Lw.R.shape[0]-1); dry=~binary_dilation(Lw.wet,iterations=2)[gi,gc]; rx_=np.where(z['rockc']&land&(z['X'][...,2]>1.),dist,1e9); foot=np.sort(rx_,0)[12]; foot=np.array([np.median(foot[max(0,q-24):q+25]) for q in range(W)]); reg=dry&(np.nan_to_num(P,nan=-99)>-2.4)&((bg>118)&(bg<184))[:,None]&((dd>18)&(dd<150))[None]&((Q&3)!=2)&np.isfinite(P)&((z['Zg']>.5)|(dd[None]>foot[:,None])); print(f'of the sight lines onto the hill {N[reg].sum()/max(seen[reg].sum(),1):.2%} find it open')
np.save(S+'/N.npy',N); M=(N>=1)&reg; M=binary_dilation(M,np.ones((9,3)))&reg; lab,n=label(M,np.ones((3,3))); cnt=np.bincount(lab.ravel(),weights=N.ravel()); M=(cnt>=4)[lab]&(lab>0); Pf=np.where(np.isfinite(P),P,np.nanmin(P)); Ps=median_filter(Pf,(9,3)); rng=np.random.default_rng(5); c,i=np.nonzero(M); d=dd[i]; up=np.abs(Ps[c,np.minimum(i+1,ND-1)]-Ps[c,i]); sp=np.maximum(.0014*d,.07); area=d*2*np.pi/W*np.hypot(DS,np.minimum(up,6)); k=rng.poisson(area/sp**2); c,i=np.repeat(c,k),np.repeat(i,k); f=rng.random(len(c)); a=(c+rng.random(len(c)))/W*2*np.pi; d=dd[i]+(f-.5)*DS; h=Ps[c,i]*(1-f)+Ps[c,np.minimum(i+1,ND-1)]*f; p=np.stack([C[0]+d*np.sin(a),C[1]+d*np.cos(a),h],1)
gd=(Ps[c,np.minimum(i+1,ND-1)]-Ps[c,i])/DS; ga=(Ps[(c+8)%W,i]-Ps[(c-8)%W,i])/(16*d*2*np.pi/W); al=np.stack([np.sin(a),np.cos(a),0*a],1); ac=np.stack([np.cos(a),-np.sin(a),0*a],1); nn=np.array([0,0,1.])-np.clip(gd,-8,8)[:,None]*al-np.clip(ga,-3,3)[:,None]*ac; nn/=np.linalg.norm(nn,axis=1,keepdims=True)
y=((e1-np.degrees(np.arctan2(h-C[2],d)))*ppd).astype(int).clip(0,H-1); x=(np.degrees(a)*ppd).astype(int)%W; vis=land[y,x]&(np.abs(dist[y,x]-d)<.03*d+.5); rock=(cv2.blur((Q>=4).astype(np.float32),(9,41))>.5*np.maximum(cv2.blur((np.isfinite(P)&((Q&3)!=2)).astype(np.float32),(9,41)),1e-3))[c,i]          # (of what lies before the crest: a pinnacle's tip got the sand's colour)
          # (which of the two it is changed from one column to the next: a fence)

ty0,ty1,tx0,tx1=int((e1-9)*ppd),int((e1-1.5)*ppd),int(131*ppd),int(150*ppd); TL=im[ty0:ty1,tx0:tx1]; pwt=61*.0007272; fold=lambda v,n:np.abs((v.astype(int)%(2*n))-n+.5).astype(int).clip(0,n-1); u_,v_=p[:,0]*.87+p[:,1]*.5+p[:,2]*.35,p[:,1]*.87-p[:,0]*.5+p[:,2]*.35; til=TL[fold(v_/pwt,len(TL)),fold(u_/pwt,TL.shape[1])]
sandc=np.zeros((W,3)); 
for q in range(W):
    m=land[:,q]&~massif[:,q]&(dist[:,q]>45)&(dist[:,q]<110); sandc[q]=np.median(bare[m,q],0) if m.sum()>6 else np.nan
ok=np.isfinite(sandc[:,0]); sandc=np.stack([np.interp(np.arange(W),np.flatnonzero(ok),sandc[ok,q]) for q in range(3)],1); from scipy.ndimage import gaussian_filter as gf_
def soft(I_,m_): n_=gf_(m_.astype(np.float32),(30,30),mode=('nearest','wrap')); return np.stack([gf_(np.where(m_,I_[...,k_],0).astype(np.float32),(30,30),mode=('nearest','wrap')) for k_ in range(3)],-1)/np.maximum(n_,1e-3)[...,None],n_
def noise(q_,s_,seed_):          # smooth noise in the plane, -1 to 1
    r_=np.random.default_rng(seed_).uniform(-1,1,(257,257)); u_=q_[:,:2]/s_+40.; i_=np.floor(u_).astype(int); f_=u_-i_; f_=f_*f_*(3-2*f_); g_=lambda a_,b_:r_[(i_[:,0]+a_)%257,(i_[:,1]+b_)%257]; return (g_(0,0)*(1-f_[:,0])+g_(1,0)*f_[:,0])*(1-f_[:,1])+(g_(0,1)*(1-f_[:,0])+g_(1,1)*f_[:,0])*f_[:,1]
def lay_(T_,a,c,px,cell,seed):          # pieces of a small picture side by side, each cell with one of its own: no pattern that comes back
    u,v=a/cell,c/cell; i,j=np.floor(u).astype(int),np.floor(v).astype(int); f,g=u-i,v-j; o=0; n=0
    for di in (0,1):
        for dj in (0,1):
            h_=((i+di)*73856093^(j+dj)*19349663^seed)&0x7fffffff; r1,r2_=(h_*16807%2147483647)%9973/9973,(h_*48271%2147483647)%9967/9967; wt_=((f if di else 1-f)*(g if dj else 1-g))**5+1e-9; s_=T_[fold(c/px+r1*3*len(T_),len(T_)),fold(a/px+r2_*3*T_.shape[1],T_.shape[1])]; o=o+s_*wt_[:,None]; n=n+wt_
    return o/n[:,None]
RG=im[int((e1-10.2)*ppd):int((e1-6.2)*ppd),int(153*ppd):int(160*ppd)].astype(np.float32); gr_=(RG[...,1]-(RG[...,0]+RG[...,2])/2)/np.maximum(RG.mean(-1),1)>.09; RG=np.where(cv2.dilate(gr_.astype(np.uint8),np.ones((3,3),np.uint8))[...,None]>0,np.roll(RG,(37,61),(0,1)),RG); RS=RG.mean((0,1)); pwr=95*.0007272          # the blocky ridge (bearing 153 to 162, 6 to 11 degrees up), about 95 m away
EY=C+np.array([-6.,6.,22.])          # laid out as somebody sees it who stands high enough to see it at all (flat on the ground it drew out into lines)
def ridge_(p):          # bgb over its mean
    q_=p-EY; a=np.arctan2(q_[:,0],q_[:,1])*95.; c=np.arcsin(q_[:,2]/np.linalg.norm(q_,axis=1))*95.
    return lay_(RG,a,c,pwr,3.5,11)/RS
SR,nr_=soft(im,z['rockc']&land&~((im[...,1].astype(float)-(im[...,0].astype(float)+im[...,2])/2)/np.maximum(im.mean(-1),1)>.09)); SS,ns_=soft(bare,land&~massif); TS=TL.astype(np.float32).mean((0,1)); grain=(.90+.16*rng.random(len(c))+.07*noise(p,2.3,1)+.07*noise(p,.7,2)-.22*(rng.random(len(c))<.05))[:,None]; sand_=np.where((ns_[y,x]>.05)[:,None],SS[y,x],sandc[c]); col=np.where(rock[:,None],np.where((nr_[y,x]>.05)[:,None],SR[y,x],TS)*ridge_(p),sand_*grain).clip(0,255).astype(np.float32)[:,::-1]          # (softened colour of the photo with the cliff's grain by place: its single rows carried on made lines)
np.savez(out,p=p.astype(np.float32),n=nn.astype(np.float32),k=col,s=sp.repeat(k).astype(np.float32) if len(sp)==len(k) else np.maximum(.0014*d,.07).astype(np.float32)); print(f'{len(p):,} discs into {M.sum():,} open cells ({vis.mean():.0%} of them the panorama shows, {(~vis&rock).mean():.0%} rock and {(~vis&~rock).mean():.0%} sand made up); {time.time()-t0:.0f} s')

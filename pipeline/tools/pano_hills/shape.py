# the hill as a surface: its ground as height by bearing and distance round the panorama's place, bushes and lone rocks upright at their foot, rock as the depth map has it; and points spread evenly over it where the scene has nothing good
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import numba as nb, time
from scipy.ndimage import gaussian_filter, median_filter, binary_dilation, binary_erosion, label, distance_transform_edt
S=sys.argv[1]; t0=time.time(); ppd=24; e0,e1=-14,22; hz=np.load(S+'/hill.npz'); C=hz['C'].astype(float); K_=np.load(S+'/classes.npz'); land,massif,bush,car=(K_[k] for k in ('land','massif','bush','car')); im=cv2.imread(S+'/clean.png'); H,W=land.shape
bad=hz['sky']|~np.isfinite(hz['full']); f12=np.where(bad,np.nan,hz['full']); i_=distance_transform_edt(bad,return_distances=False,return_indices=True); l12=np.log(f12[tuple(i_)]).astype(np.float32); k3=np.ones((3,3),np.uint8); el3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
for _ in range(2): lo,hi=cv2.erode(l12,el3),cv2.dilate(l12,el3); j=(hi-lo)>.045; l12=np.where(j,np.where(l12-lo<hi-l12,lo,hi),l12)
soft=cv2.resize(l12,(W,H),interpolation=cv2.INTER_LINEAR); hard=cv2.resize(l12,(W,H),interpolation=cv2.INTER_NEAREST); lo,hi=cv2.erode(soft,k3),cv2.dilate(soft,k3); full=np.exp(np.where(hi-lo>.03,hard,soft)).astype(np.float64)
near12=cv2.erode(full.astype(np.float32),np.ones((11,9),np.uint8)); rimsky=(cv2.dilate((~land).astype(np.uint8),np.ones((13,9),np.uint8))>0)&land&massif; full=np.where(rimsky,np.minimum(full,near12*1.015),full)          # (the last pixels before the sky are as far as the rock under them)
e=np.radians(e1-(np.arange(H)+.5)/ppd); b=np.radians((np.arange(W)+.5)/ppd); bd=np.degrees(b); 
# rock (and earth) country: where most of what lies near by, and as far away, is grey or dark. What lies behind an edge doesn't count: the sand on the terrace over the bank is sand
ld_=np.log(full)[::2,::2]; gr=K_['grey'][::2,::2].astype(np.float32); la=land[::2,::2].astype(np.float32); num=np.zeros_like(gr); den=np.zeros_like(gr); st=.12; sm2=lambda v:cv2.GaussianBlur(np.concatenate([v[:,-60:],v,v[:,:60]],1),(0,0),.55*ppd)[:,60:-60]
for q_ in np.arange(math.log(12),math.log(260),st): wk=np.clip(1-np.abs(ld_-q_)/st,0,1).astype(np.float32)*la; num+=wk*sm2(wk*gr)/np.maximum(sm2(wk),1e-3); den+=wk
massif=cv2.resize(num/np.maximum(den,1e-3),(W,H),interpolation=cv2.INTER_LINEAR)>.52; massif&=land; lab,n=label(massif); big=np.bincount(lab.ravel()); massif=np.isin(lab,np.flatnonzero(big>5000)[1:]) if big[0]>5000 else np.isin(lab,np.flatnonzero(big>5000)); bush=median_filter((land&~massif&K_['look']&~car).astype(np.uint8),3)>0; bank=massif&((bd>10)&(bd<110))[None]&(full<40); rockc=massif&~bank; inz=(np.degrees(b)>=334)|(np.degrees(b)<=199); D0,DS,ND=8.,.25,1000
V=np.load('env2/pirca2-09-b/votes.npz'); rv,dem=V['r'],V['dem'].astype(float); F,half,cell=hz['F'],float(hz['half']),float(hz['cell'])
def at(x_,y_):
    q=(np.log(np.maximum(np.hypot(x_,y_),rv[0])/rv[0])/np.log(rv[1]/rv[0])).clip(0,len(rv)-1.001); a=(np.arctan2(x_,y_)%(2*np.pi))/(2*np.pi)*dem.shape[1]; i,j=q.astype(int),a.astype(int)%dem.shape[1]; j1=(j+1)%dem.shape[1]; f,g=q-i,a-a.astype(int); return (dem[i,j]*(1-g)+dem[i,j1]*g)*(1-f)+(dem[i+1,j]*(1-g)+dem[i+1,j1]*g)*f
dd=D0+(np.arange(ND)+.5)*DS; X_,Y_=C[0]+dd[None]*np.sin(b)[:,None],C[1]+dd[None]*np.cos(b)[:,None]; G=at(X_,Y_)+cv2.remap(F.astype(np.float32),((X_+half)/cell-.5).astype(np.float32),((Y_+half)/cell-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
@nb.njit(parallel=True)
def profile(full,use,rock,e,G,Cz,D0,DS,ND,rc):          # per bearing, from below upwards: the ground from one pixel to the next; where the next is a good deal farther, something hides what lies between
    H,W=full.shape; P=np.full((W,ND),np.nan); Q=np.zeros((W,ND),np.uint8)
    for x in nb.prange(W):
        ld,lz,lr,te=-1.,0.,0,0.
        for y in range(H-1,-1,-1):
            if not use[y,x]: continue
            d=full[y,x]*np.cos(e[y]); z=Cz+full[y,x]*np.sin(e[y]); r=1 if rock[y,x] else 0; te=np.tan(e[y]); i1=int((d-D0)/DS)
            if ld>0:
                i0=int((ld-D0)/DS)
                if d>=ld:
                    hid=d-ld>.045*d+1
                    for i in range(max(i0+1,0),min(i1,ND-1)+1):
                        q=D0+(i+.5)*DS; f=min(max((q-ld)/max(d-ld,1e-6),0),1); v=lz+(z-lz)*f
                        if hid and rc[x]:          # (between rocks: a slope that sags a little; over a long gap low ground and scree under the far rock. Flat and then up a wall at its far end showed from above, and a slope all the way made a column under a lone peak, 2026-12-27)
                            gp=d-ld; t_=min(max((q-(d-8))/8,0.),1.); v=lz+(z-lz)*(f if gp<=10 else .35*f+.65*t_**1.5)-min(.1+.2*gp*f*(1-f),1.2)*(1. if gp<=10 else .3)
                        elif hid: v=min(v-.1,max(G[x,i],lz-.5+(z-lz)*f*.3))
                        if not (P[x,i]>v): P[x,i]=v; Q[x,i]=(3 if hid else 1)+4*(1 if r and lr else 0)
                else:
                    for i in range(max(i1,0),min(i0,ND-1)+1):
                        if not (P[x,i]>z): P[x,i]=z; Q[x,i]=1+4*r
            ld,lz,lr=d,z,r
        if ld>0:
            for i in range(max(int((ld-D0)/DS)+1,0),ND):
                q=D0+(i+.5)*DS; P[x,i]=min(G[x,i],Cz+q*te-.3-.004*q); Q[x,i]=2
    return P,Q
use=land&~bush&inz[None]&~car; P,Q=profile(full,use,massif,e,G,C[2],D0,DS,ND,(bd>118)&(bd<200)); Qr=(Q>=4)&((bd>108)&(bd<330))[:,None]          # Q: 1 seen, 3 hidden between, 2 behind the crest; +4 rock
sand=np.isfinite(P)&((Q&3)!=2)&(Q<4); g=lambda m,s:gaussian_filter(m,s,mode=('wrap','nearest')); n=g(sand.astype(float),(10,5)); Ps=g(np.where(sand,P,0),(10,5))/np.maximum(n,1e-6); P=np.where(sand,Ps,P)
Pa=(P-C[2])/dd[None]; vis_=np.where((Q&3)!=2,Pa,-9); vis_=np.where(np.isfinite(vis_),vis_,-9); kc=vis_.argmax(1); am=vis_.max(1); usex=use&~massif; ty=np.where(usex.any(0),usex.argmax(0),0); okc=usex.any(0)&(Q[np.arange(W),kc]<4)&(am>-1); need=np.where(okc,np.clip((np.tan(e[ty])-am)*dd[kc],0,.9),0); wn=gaussian_filter(okc.astype(float),12,mode='wrap'); need=np.where(okc,gaussian_filter(need,12,mode='wrap')/np.maximum(wn,1e-3),0); up_=np.clip((dd[None]-dd[kc][:,None]+22)/22,0,1); up_=up_*up_*(3-2*up_); P=P+need[:,None]*up_*((Q<4)); print('sand crest raised by (50, 95%%) %.2f, %.2f m'%tuple(np.percentile(need[okc],[50,95])))
@nb.njit(parallel=True)
def meet(P,e,Cz,D0,DS,ND):          # where each line of sight first meets the ground
    W=len(P); H=len(e); o=np.zeros((H,W))
    for x in nb.prange(W):
        m=-9.; i=0; top=-9.; it=0
        for k in range(ND):
            if P[x,k]==P[x,k]:
                a=(P[x,k]-Cz)/(D0+(k+.5)*DS)
                if a>top: top=a; it=k
        for y in range(H-1,-1,-1):
            t=np.tan(e[y])
            while i<ND and not (P[x,i]==P[x,i] and (P[x,i]-Cz)/(D0+(i+.5)*DS)>=t): i+=1
            if i>=ND: o[y,x]=-(D0+(it+.5)*DS); i=it; continue          # (over the crest: its distance, marked)
            if i>0 and P[x,i-1]==P[x,i-1]: a0=(P[x,i-1]-Cz)/(D0+(i-.5)*DS)-t; a1=(P[x,i]-Cz)/(D0+(i+.5)*DS)-t; o[y,x]=D0+(i-.5+(-a0)/max(a1-a0,1e-9))*DS
            else: o[y,x]=D0+(i+.5)*DS
    return o
hd=np.abs(meet(P,e,C[2],D0,DS,ND)); full_d=full*np.cos(e)[:,None]; fl_=np.log(full_d); rs_=np.zeros_like(fl_); rs_[4:-4]=fl_[:-8]-fl_[8:]; edge_=(rs_>.15)&land&(cv2.dilate(massif.astype(np.uint8),np.r_[np.zeros((6,1),np.uint8),np.ones((7,1),np.uint8)])>0); k_=np.zeros((25,3),np.uint8); k_[12:]=1; just=cv2.dilate(edge_.astype(np.uint8),k_)>0; hd=np.where(just&land&~massif&(full_d>1.04*hd),full_d,hd)          # (the first rows over an edge show what lies behind it, not the ground in between)
dist=np.where(massif,full_d,hd)
# what stands on the sand: upright, leaning back a little more the taller it is
@nb.njit(parallel=True)
def stand(bush,hd,e,Cz):          # (bits right over one another are one plant, up to 1.1 m of it: behind an edge the ground lies so flat to the eye that the upper bit would land far behind)
    H,W=bush.shape; base=np.zeros((H,W)); zb=np.zeros((H,W))
    for x in nb.prange(W):
        y=H-1; ly=-99; ld=0.; lz=0.
        while y>=0:
            if not bush[y,x]: y-=1; continue
            y1=y
            while y>=0 and bush[y,x]: y-=1
            f=min(y1+1,H-1); d=hd[f,x]; z=Cz+d*np.tan(e[f])
            if ly-y1<9 and d>1.06*ld+.3 and Cz+ld*np.tan(e[y+1])-lz<1.1: d,z=ld,lz
            for q in range(y+1,y1+1): base[q,x]=d; zb[q,x]=z
            ly=y+1; ld=d; lz=z
    return base,zb
base,zb=stand(bush,hd,e,C[2]); m=bush.astype(float); sm=lambda v:gaussian_filter(v*m,(2,2.5),mode=('nearest','wrap'))/np.maximum(gaussian_filter(m,(2,2.5),mode=('nearest','wrap')),1e-3); base=np.where(bush,sm(base),0); zb=np.where(bush,sm(zb),0); h=np.maximum(C[2]+base*np.tan(e)[:,None]-zb,0)
lab,n=label(bush); tuft=lab.copy(); from scipy.ndimage import find_objects, maximum as mx; bx=find_objects(lab); ids=np.arange(1,n+1); hb=np.r_[0,np.maximum(mx(h,lab,ids),.05)]; xc=np.r_[0,[(q[1].start+q[1].stop-1)/2 for q in bx]]; wb=np.r_[1,[(q[1].stop-q[1].start) for q in bx]]; dm=np.r_[1,mx(base,lab,ids)]; wm=wb*dm*.0007272; Rb=.5*np.clip(wm,.9*hb,2.4*hb); u=(np.arange(W)[None]-xc[lab])/(wb[lab]/2+.5); hc=np.maximum(hb[lab]*np.sqrt(np.clip(1-u*u,.1,1)),h+.02); q=np.clip(h/hc,0,1); Rd=Rb[lab]*np.sqrt(np.clip(1-u*u,.15,1)); off=Rd*(1-np.sqrt(1-q*q)); db=base+off; back=np.where(bush,2*(Rd-off),0); crag=(hb>.8)|(wm>3.2); crag[0]=False; crag=crag[lab]; db=np.where(crag,np.maximum(gaussian_filter(full_d,1.2),base-.3),db); back[crag]=0; dist=np.where(bush,db,dist); print('outcrops taken from the depth map:',len(np.unique(lab[crag]))); print(f'{n} standing things; height above their foot, m (50, 90, 99%):',np.percentile(hb[1:],[50,90,99]).round(2),'how deep:',np.percentile(2*Rb[1:],[50,90,99]).round(2))
X=np.stack([C[0]+dist*np.sin(b)[None],C[1]+dist*np.cos(b)[None],C[2]+dist*np.tan(e)[:,None]],-1); X[~land]=np.nan
# where the scene has nothing good: open, or something far behind; and a rim round the large gaps, for the old model's edge there is made of feathers
z=np.load(S+'/seen_s.npz'); a_,ds=z['a'],z['d']; t=np.linalg.norm(X-C,axis=-1); gap=land&inz[None]&(X[...,2]>-1.)&(dist>18)&(a_<.8); lab,n=label(gap); big=np.bincount(lab.ravel()); wide=np.isin(lab,np.flatnonzero(big>1500)[1:]) if big[0]>1500 else np.isin(lab,np.flatnonzero(big>1500)); el=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*int(r)+1,)*2); wide=cv2.morphologyEx(wide.astype(np.uint8),cv2.MORPH_CLOSE,el(8))>0; wide=cv2.morphologyEx(wide.astype(np.uint8),cv2.MORPH_OPEN,el(.3*ppd))>0; zone=(cv2.dilate(wide.astype(np.uint8),el(.8*ppd))>0)&land&inz[None]&(X[...,2]>-1.); small=np.zeros_like(zone); print(f'gap {gap.sum()/ppd**2:.0f} square degrees, with its rim {zone.sum()/ppd**2:.0f}; specks elsewhere {(small&~zone).sum()/ppd**2:.1f}')
@nb.njit(parallel=True)
def ours(full,use,zone,bank,e,D0,DS,ND):          # by bearing and distance: whether the ground there is made anew. Not under the bank's edge, which hangs over; all of it behind that edge (the old ground lay 2 m too low there: a trench)
    H,W=full.shape; Z=np.zeros((W,ND),np.float32)
    for x in nb.prange(W):
        i0=-1; f=0.; was=0; top=False; any_=False
        for y in range(H):
            if zone[y,x] and not bank[y,x]: any_=True; break
        for y in range(H-1,-1,-1):
            if not use[y,x]: continue
            d=full[y,x]*np.cos(e[y]); i1=int((d-D0)/DS); f=1. if zone[y,x] and not bank[y,x] else 0.
            if any_ and was>20 and i1-i0>1.2/DS: top=True
            if top: f=1.
            for i in range(max(min(i0+1,i1),0),min(i1,ND-1)+1):
                if not (top and Z[x,i]==0 and i<=i0): Z[x,i]=f
            i0=max(i0,i1) if f==0 or top else i1; was=was+1 if bank[y,x] else 0
        for i in range(max(i0+1,0),ND): Z[x,i]=f
    return Z
Zg=ours(full,use,zone,bank,e,D0,DS,ND)
np.savez_compressed(S+'/shape.npz',Zg=Zg,rockc=rockc,massif=massif,Qr=Qr,dist=dist.astype(np.float32),back=back.astype(np.float32),lab=tuft.astype(np.int32),X=X.astype(np.float32),P=P.astype(np.float32),Q=Q,D0=D0,DS=DS,zone=zone,small=small,G=G.astype(np.float32),C=C)
# points, evenly over the surface
@nb.njit
def spread(X,go,C,slope,least,rock,tall):
    H,W=go.shape; n=0; cap=3_000_000; p=np.empty((cap,3)); uv=np.empty((cap,2)); s=np.empty(cap)
    for y in range(1,H-1):
        for x in range(W):
            if not go[y,x]: continue
            q=X[y,x]; r=np.hypot(q[0],q[1]); sp=max(slope*r,least)*(1. if rock[y,x] or tall[y,x] else 1.4); dx=X[y,(x+1)%W]-q; dy=X[y-1,x]-q; dz=q-X[y+1,x]; d=np.sqrt(((q-C)**2).sum()); w=d*.0007272
            def_=np.sqrt((dy**2).sum()); lo=np.sqrt((dz**2).sum()); jump=.0045*d+.2 if rock[y,x] or tall[y,x] else .06*d+1.
            if tall[y,x] and not tall[y-1,x]: def_=9e9
            if not (def_<jump): def_=lo if lo<jump else w; dy=dz if lo<jump else np.array([0.,0.,w])
            if not (np.sqrt((dx**2).sum())<jump): dx=np.array([0.,0.,0.])
            c=w*max(def_,w)/sp**2; u=(.7548776662*x+.5698402909*y)%1; k=int(c+u)
            for j in range(k):
                if n>=cap: return p[:n],uv[:n],s[:n]
                f=(j+(.754877*(n%1000003))%1)/k-.5; g=(.569840*(n%1000003))%1-.5; p[n]=q+f*dy+g*dx; uv[n,0]=x+g; uv[n,1]=y-f; s[n]=sp; n+=1
    return p[:n],uv[:n],s[:n]
go=(zone|small)&~np.isnan(X[...,0]); p,uv,s=spread(np.nan_to_num(X,nan=1e6),go,C,.0018,.08,massif,bush)
Xs=np.stack([np.where(np.isnan(X[...,k]),np.nanmedian(X[...,k]),X[...,k]) for k in range(3)],-1); Xg=np.stack([gaussian_filter(Xs[...,k],1.5,mode=('nearest','wrap')) for k in range(3)],-1); nn=np.cross(np.roll(Xg,-1,1)-np.roll(Xg,1,1),np.roll(Xg,1,0)-np.roll(Xg,-1,0)); nn/=np.linalg.norm(nn,axis=-1,keepdims=True)+1e-9; D=C-Xs; D/=np.linalg.norm(D,axis=-1,keepdims=True); nn*=np.sign((nn*D).sum(-1,keepdims=True)); nn[bush]=(D+np.array([0,0,.5]))[bush]; nn/=np.linalg.norm(nn,axis=-1,keepdims=True)
ix,iy=(uv[:,0]+.5).astype(int)%W,(uv[:,1]+.5).astype(int).clip(0,H-1); k=cv2.remap(im,np.clip(uv[:,0],0,W-1).astype(np.float32).reshape(-1,1)[:30000*(len(uv)//30000)].reshape(-1,30000),uv[:,1].astype(np.float32)[:30000*(len(uv)//30000)].reshape(-1,30000),cv2.INTER_LINEAR).reshape(-1,3)[:,::-1]; k=np.concatenate([k,im[iy,ix][len(k):,::-1]]); kind=np.where(massif[iy,ix],2,np.where(bush[iy,ix],1,0)); np.savez(S+'/pts.npz',p=p.astype(np.float32),n=nn[iy,ix].astype(np.float32),k=k.astype(np.float32),s=s.astype(np.float32),kind=kind.astype(np.uint8),c=np.full(len(p),3,np.uint8),v=np.ones(len(p),np.uint8),firm=np.ones(len(p),bool))

Z_=np.load(S+'/pts.npz'); o={f:Z_[f] for f in Z_.files}; o['bush']=np.where(o['kind']==1,tuft[iy,ix],0).astype(np.int32); j=np.flatnonzero((o['kind']==1)&(back[iy,ix]>.6*o['s'])&(h[iy,ix]>.15*hc[iy,ix])); r_=np.stack([np.sin(b)[ix[j]],np.cos(b)[ix[j]],np.zeros(len(j))],1); ex={f:v[j].copy() for f,v in o.items()}; ex['p']=(ex['p']+back[iy[j],ix[j],None]*r_).astype(np.float32); ex['n']=ex['n']-2*(ex['n']*r_).sum(1,keepdims=True)*r_; ex['n']=ex['n'].astype(np.float32); ex['k']=(ex['k']*.92).astype(np.float32); ex['firm'][:]=False; ex['v'][:]=0
# rock that a nearer rock hides from the panorama: the surface carried on under the line of sight, with the look of the rock beside it

@nb.njit
def behind(full,use,rock,crag,zone,e,P,Cz,C,b,slope,least,D0,DS,ND):
    H,W=full.shape; cap=900_000; n=0; p=np.empty((cap,3)); uv=np.empty((cap,2)); s=np.empty(cap); gw=np.zeros(cap)
    for x in range(W):
        ld=-1.; lz=0.; ly=0
        for y in range(H-1,-1,-1):
            if not use[y,x]: continue
            d=full[y,x]*np.cos(e[y]); z=Cz+full[y,x]*np.sin(e[y]); g=d-ld
            if ld>0 and rock[y,x] and rock[ly,x] and zone[y,x] and g>.0045*d+.2 and g<40 and (g<2.5 or (crag[y,x] and crag[ly,x])):
                k=int(g/.05); pw=d*.0007272
                for q in range(k):
                    f=(q+.5)/k; dq=ld+g*f
                    if g>.045*d+1: i=min(max(int((dq-D0)/DS),0),ND-1); zq=P[x,i]
                    else: zq=lz+(z-lz)*f-.15*g*4*f*(1-f)
                    sp=max(slope*dq,least); u=(.7548776662*x+.5698402909*q)%1
                    if u>dq*.0007272*.05*1.15/sp**2: continue
                    m=min(int(min(f,1-f)*g/pw),46); r=ly+m if f<.5 else y-m
                    if r<0 or r>=H or not rock[r,x]: r=ly if f<.5 else y
                    if n>=cap: return p[:n],uv[:n],s[:n],gw[:n]
                    j=x+(.569840*n)%1-.5; bb=(j+.5)/W*2*np.pi; p[n,0]=C[0]+dq*np.sin(bb); p[n,1]=C[1]+dq*np.cos(bb); p[n,2]=zq; uv[n,0]=min(max(j,0),W-1); uv[n,1]=r; s[n]=sp; gw[n]=1. if g>2.5 else 0.; n+=1
            ld,lz,ly=d,z,y
    return p[:n],uv[:n],s[:n],gw[:n]
FINE=len(sys.argv)>2; rockc=massif&~bank; hp,hu,hs,hw=behind(full,use,massif&((bd>116)&(bd<201))[None],rockc,zone,e,P,C[2],C,b,*((.0012,.055) if FINE else (.0024,.1)),D0,DS,ND); rq_=cv2.blur((Q>=4).astype(np.float32),(9,41))>.5*np.maximum(cv2.blur((np.isfinite(P)&((Q&3)!=2)).astype(np.float32),(9,41)),1e-3); o_=hp-C; kq=rq_[(np.arctan2(o_[:,0],o_[:,1])/(2*np.pi)%1*W).astype(int)%W,((np.hypot(o_[:,0],o_[:,1])-D0)/DS).astype(int).clip(0,ND-1)]; hp,hu,hs,hw=hp[kq],hu[kq],hs[kq],hw[kq]; hy,hx=(hu[:,1]+.5).astype(int),(hu[:,0]+.5).astype(int)%W; nh=len(hp); ty0,ty1,tx0,tx1=int((e1-9)*ppd),int((e1-1.5)*ppd),int(131*ppd),int(150*ppd); TL=im[ty0:ty1,tx0:tx1]; pwt=61*.0007272; fold=lambda v,n:np.abs((v.astype(int)%(2*n))-n+.5).astype(int).clip(0,n-1)
def tile(p): a,c=p[:,0]*.87+p[:,1]*.5+p[:,2]*.35,p[:,1]*.87-p[:,0]*.5+p[:,2]*.35; return TL[fold(c/pwt,len(TL)),fold(a/pwt,TL.shape[1])][:,::-1].astype(np.float32)
rkm=rockc&land&~((im[...,1].astype(float)-(im[...,0].astype(float)+im[...,2])/2)/np.maximum(im.mean(-1),1)>.09); ns_=gaussian_filter(rkm.astype(np.float32),(30,30),mode=('nearest','wrap')); SOFT=np.stack([gaussian_filter(np.where(rkm,im[...,k],0).astype(np.float32),(30,30),mode=('nearest','wrap')) for k in range(3)],-1)/np.maximum(ns_,1e-3)[...,None]; TS=TL.astype(np.float32).mean((0,1))[::-1]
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
def look(p,y,x): return (SOFT[y,x]*ridge_(p))[:,::-1].clip(0,255)          # rgb
up=np.zeros((nh,3)); up[:,2]=.9; up[:,:2]=-.43*np.stack([np.sin(b)[hx],np.cos(b)[hx]],1); add=dict(p=hp.astype(np.float32),n=up.astype(np.float32),k=look(hp,hy,hx).astype(np.float32),s=hs.astype(np.float32),kind=np.full(nh,3,np.uint8),c=np.full(nh,3,np.uint8),v=np.zeros(nh,np.uint8),firm=np.zeros(nh,bool),bush=np.zeros(nh,np.int32)); o={f:np.concatenate([o[f],ex[f],add[f]]) for f in o}; np.savez(S+('/fine.npz' if FINE else '/pts.npz'),**(add if FINE else o)); print(f"{len(ex['p']):,} more for the far half of the bushes, {nh:,} for rock that nearer rock hides")
print(f'{len(p):,} points: sand {(kind==0).sum():,}, standing {(kind==1).sum():,}, rock {(kind==2).sum():,}; {time.time()-t0:.0f} s')
sk=lambda m:np.where(m.any(0),m.argmax(0),-1); tl=sk(land); Pa=(P-C[2])/dd[None]; crest=np.degrees(np.arctan(np.nanmax(np.where((Q&3)!=2,Pa,-9),1))); real=e1-tl/ppd; o=[(int(q),round(float(np.median((crest-real)[int(q*ppd):int(q*ppd)+24])),2)) for q in list(range(334,360,5))+list(range(0,206,8))]; print("the ground's crest over the picture's skyline, degrees:",o)

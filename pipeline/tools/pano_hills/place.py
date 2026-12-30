# what stands on the ground behind the bank and beyond the crests: the shrubs the photo shows, each in its place, as wide, as high and of its colour, but as splats of a shrub the drone measured; as many of the same kinds where the bank or the crest hides the ground (made up); and the roof of the overhang (made up, of the same sand)
# place.py <hill dir> <land version>   (after paint.py)  -> placed.npz, placed_l.npz (the phone's)
import sys; sys.path.insert(0,sys.argv[1]); from shrubs import *; from top import above,PX,X0,Y1; from shore_lib import Land; from scipy.ndimage import find_objects, binary_dilation, gaussian_filter, map_coordinates
S,ver=sys.argv[1:3]; ppd=24; e1=22; z=np.load(S+'/shape.npz'); C=z['C'].astype(float); P,Q=z['P'].astype(float),z['Q']; W,ND=P.shape; D0,DS=float(z['D0']),float(z['DS']); q=np.load(S+'/painted.npz'); La=Land('env2/app',f'pirca2-09_land_{ver}'); lip=np.load(S+'/lip.npz'); t=np.load(S+'/top.npz'); K=Shrubs(S); rng=np.random.default_rng(11); dth=360/La.cols
def at(M,x,y):          # a field of the painted ground at a place (rings by columns)
    g=np.hypot(x,y); a=(np.degrees(np.arctan2(x,y))%360)/dth; c0=np.floor(a).astype(int)%La.cols; c1=(c0+1)%La.cols; f=a-np.floor(a); o=[]
    for c in (c0,c1):
        lo=np.zeros(len(g),int); hi=np.full(len(g),La.R.shape[0]-1)
        while (hi-lo>1).any(): m=(lo+hi)//2; up=La.R[m,c]<=g; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        r0,r1=La.R[lo,c],La.R[hi,c]; w=np.clip((g-r0)/np.maximum(r1-r0,1e-6),0,1); o.append(M[lo,c]*(1-w)+M[hi,c]*w)
    return o[0]*(1-f)+o[1]*f
Z=La.Z.astype(float); seen_=t['a']>120; seen_=binary_dilation(seen_[::4,::4],iterations=3)
def measured(x,y): i,j=((Y1-y)/PX/4).astype(int),((x-X0)/PX/4).astype(int); ok=(i>=0)&(j>=0)&(i<seen_.shape[0])&(j<seen_.shape[1]); o=np.zeros(len(x),bool); o[ok]=seen_[i[ok],j[ok]]; return o
polar=lambda x,y:((np.degrees(np.arctan2(x-C[0],y-C[1]))%360),np.hypot(x-C[0],y-C[1]))
def cell(M,x,y): b,d=polar(x,y); c=(b*ppd).astype(int)%W; i=((d-D0)/DS).astype(int); return np.where((i>=0)&(i<ND),M[c,i.clip(0,ND-1)],0)
# 1. the shrubs in the photo
R=np.load(S+'/plants.npy'); bx=find_objects(z['lab']); inz=np.array([z['zone'][bx[int(i)-1]][z['lab'][bx[int(i)-1]]==int(i)].mean() for i in R[:,0]]); be=R[:,5]; gr=K.gr_(R[:,9:12]); lum=R[:,9:12].mean(1); east=(be>334)|(be<118); take=east&(inz>.5)&(R[:,6]>=.15)&(R[:,4]<125)&~((R[:,6]>1.2)&(be>96)&(be<200))&~((R[:,6]>1.2)&(gr<.0)); T=[]
for r in R[take]:
    n=int(np.clip(round(r[6]/max(1.9*r[7],.35)),1,3)) if r[6]>.8 else 1; b=np.radians(r[5]); s_=np.array([np.cos(b),-np.sin(b)])
    for k in range(n): o=(k-(n-1)/2)*r[6]/n; T.append((r[1]+s_[0]*o,r[2]+s_[1]*o,.92*r[6]/n*(1.12 if n>1 else 1),r[7],*r[9:12],0))
T=np.array(T); print(f'{take.sum()} shrubs of the photo, {len(T)} to set down')
# 2. where nothing shows it: strewn at random, sizes and colours those of the photo's own
kinds=R[east&(be<360)&(inz>.5)&(R[:,6]>.2)&(R[:,6]<1.5)&(R[:,4]>42)&(R[:,4]<85)&((be>334)|(be<96))]; RM=178.; n=int(.30*np.pi*RM**2); a=rng.uniform(0,2*np.pi,n); g=RM*np.sqrt(rng.random(n)); x,y=g*np.sin(a),g*np.cos(a); b,d=polar(x,y); new=np.maximum(at(q['w'].astype(float),x,y),at(q['wb'].astype(float),x,y))>.6; wet=at(q['wet'].astype(float),x,y)>.05; kind=cell(Q&3,x,y); rock=cell((Q>=4).astype(np.uint8),x,y)>0; edge=np.interp(b,lip['bg'],np.nan_to_num(lip['edge'],nan=0)); side=((b>262)|(b<118)); fine_=1/(1+np.exp(-(np.sin(x/9.+1)*np.sin(y/7.)+.6*np.sin(x/4.3+2)*np.sin(y/5.1+1)+.55)*2.2)); road=(np.abs((x+13+.42*(y-44))*.92)<2.3)&(y>36)&(y<80)          # (in patches; not on the track, which goes on over the crest)
ok=side&new&~wet&~rock&~measured(x,y)&(kind!=1)&(d>edge+.7)&(rng.random(n)<fine_*np.clip((RM-g)/90,0,1))&~road&~((b>96)&(b<200)&(d>60)); x,y=x[ok],y[ok]; kd=kinds[rng.integers(0,len(kinds),len(x))]; T2=np.c_[x,y,.95*kd[:,6]*rng.uniform(.85,1.2,len(x)),kd[:,7],kd[:,9:12],np.ones(len(x))]
# not into one another
A=np.concatenate([T,T2]); from scipy.spatial import cKDTree; tr=cKDTree(A[:,:2]); keep=np.ones(len(A),bool)
for i,j in tr.query_pairs(1.4):
    if keep[i] and keep[j] and np.hypot(*(A[i,:2]-A[j,:2]))<.42*(A[i,2]+A[j,2]) and (A[i,7] or A[j,7]): keep[j if A[j,7] else i]=False
A=A[keep]; print(f'{len(A)-len(T)} more where the photo sees no ground'); x,y=A[:,0],A[:,1]; h=.45; zz=at(Z,x,y); gx=(at(Z,x+h,y)-at(Z,x-h,y))/(2*h); gy=(at(Z,x,y+h)-at(Z,x,y-h))/(2*h); lim=lambda v:v.clip(-.6,.6); far=np.hypot(x,y); zz=np.where(np.abs(gx)+np.abs(gy)>1.2,np.maximum(zz,at(Z,x+.6*np.sin(np.arctan2(x-C[0],y-C[1])),y+.6*np.cos(np.arctan2(x-C[0],y-C[1])))),zz)
near=np.maximum(8.,far-36)
# 3. the roof of the overhang
m=int(80/.05); X_,Y_=np.meshgrid(-20+(np.arange(m)+.5)*.05,-15+(np.arange(m)+.5)*.05); X_,Y_=X_.ravel(),Y_.ravel(); b,d=polar(X_,Y_); fin=np.isfinite(lip['edge']); ed=np.interp(b,lip['bg'][fin],lip['edge'][fin],left=-1,right=-1); on=(b>29.7)&(b<107)&(ed>5)&(d>ed+.03)&(d<ed+9); X_,Y_,b,d,ed=(v[on] for v in (X_,Y_,b,d,ed)); G=float(lip['G']); ZS=lip['Zs'].astype(float); zs_=lambda x,y:map_coordinates(ZS,[(y-float(lip['y0']))/G-.5,(x-float(lip['x0']))/G-.5],order=1,mode='nearest'); Zs=zs_(X_,Y_); ms=at(Z,X_,Y_); low=Zs-ms; on=low>.02; on|=(d<ed+.6); gi,gj=((Y_+15)/.05).astype(int),((X_+20)/.05).astype(int); M_=np.zeros((m,m),bool); M_[gi[on],gj[on]]=True; M_=binary_dilation(M_,np.ones((3,3)),iterations=7); on=M_[gi,gj]; Zs=np.where(low<.02,ms+.012,Zs); own_=(lambda i_,j_:(t['a'][i_,j_]>150)&(np.abs(t['z'][i_,j_]-Zs)<.9))(((Y1-Y_)/PX).astype(int),((X_-X0)/PX).astype(int)); on&=~(own_&(d>ed+.5)); print(f'roof over the overhang: {on.sum()*.0025:.0f} m2'); X_,Y_,Zs,b,d,ed=(v[on] for v in (X_,Y_,Zs,b,d,ed)); Zs=Zs-.13*np.clip(1-(d-ed)/.8,0,1)
A3=(A[:,7]>0)|True; roofz=cKDTree(np.c_[X_,Y_]); dn,jn=roofz.query(A[:,:2],distance_upper_bound=.12); zz=np.where(np.isfinite(dn),np.maximum(zz,Zs[jn.clip(0,len(Zs)-1)]),zz)          # (a shrub on the roof stands on the roof)
gs=np.zeros((len(X_),2)); 
for k,(dx,dy) in enumerate(((.3,0),(0,.3))): gs[:,k]=(zs_(X_+dx,Y_+dy)-zs_(X_-dx,Y_-dy))/.6
u=(b*ppd).astype(int)%W; v=((e1-np.degrees(np.arctan2(Zs-C[2],d)))*ppd).astype(int); BR,BW=q['BR'],q['BW']; vv=(v-8).clip(0,BR.shape[0]-1); br=BR[vv,u].astype(float); wk=(BW[vv,u]/255./.06).clip(0,1)[:,None]; br=br*wk+q['sc'][u]*(1-wk); sand=np.load(S+'/sand.npy').astype(np.float32)[...,::-1]/70.; tx=sand[(Y_/.03125).astype(int)%2048,(X_/.03125).astype(int)%2048]; fr=np.clip((d-ed)/.7,0,1)[:,None]; fr=fr*fr*(3-2*fr); col=(br*(1+(tx-1)*(1.6-.6*fr))*(.68+.32*fr)*(np.array([.92,.97,1.])*(1-fr)+fr)).clip(0,255)[:,::-1]; n3=np.c_[-gs,np.ones(len(X_))]; n3/=np.linalg.norm(n3,axis=1,keepdims=True)
def discs(p,n,c,s):
    a=np.stack([-n[:,1],n[:,0],np.zeros(len(n)),1+n[:,2]],1); r=(Ro.from_matrix(K.Rv)*Ro.from_quat(a)).as_quat(); b=np.zeros((len(p),32),np.uint8); b[:,:12]=(p@K.Rv.T*K.kf).astype('<f4').view(np.uint8).reshape(-1,12); b[:,12:24]=(np.stack([.66*s,.66*s,.15*s],1)*K.kf).astype('<f4').view(np.uint8).reshape(-1,12); b[:,24:27]=c.round(); b[:,27]=250; b[:,28:32]=(np.stack([r[:,3],r[:,0],r[:,1],r[:,2]],1)*128+128).round().clip(0,255); return b
for nm,f,step in (('placed',1.,1),('placed_l',1.7,2)):
    B,own=K.put(x,y,zz-.02,lim(gx),lim(gy),SMALL/.93*A[:,2],A[:,4:7]*1.06,np.clip(.0021*near*f,.016,.4),A[:,3]); s_=(((X_/.05).astype(int)%step==0)&((Y_/.05).astype(int)%step==0)); ro=discs(np.c_[X_,Y_,Zs][s_],n3[s_],col[s_] if step==1 else col[s_],np.full(s_.sum(),.05*step)); np.savez(f'{S}/{nm}.npz',b=np.concatenate([B,ro]),own=np.r_[own,np.full(len(ro),-1)],A=A); print(f'{nm}: {len(B):,} splats of {len(A)} shrubs, {len(ro):,} of the roof')
np.save(S+'/taken.npy',R[take][:,0].astype(int))

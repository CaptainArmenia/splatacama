"""trainset.py <work> <seeds.npz> <scene.splat> <out tiles dir> <name>@<b,e | @e,n,u>,f[xcopies] ...   the pictures the cliff is trained on: straight, in the colours of today's scene; sky = open, what is before or beside the cliff = other"""
import sys,time; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; import visitor, near_keep, numba, pycolmap; from near_tone import fwd,inv,TO,BACK,dec,enc; numba.set_num_threads(6)
W0,sf,live,out=sys.argv[1:5]; t0=time.time(); s=Src(W0); EYE=np.array([-8.2,6.2,2.9]); w,h=1936,1440; g=visitor.load(S0,live); rgb=g['rgb'].astype(float); P=g['enu']; ctr=np.array(json.load(open('scenes.json'))[S0]['center'],float); z=np.load(sf); sp,ss=z['p'].astype(float),z['s'].astype(float); os.makedirs(out+'/images',exist_ok=True); os.makedirs(out+'/sparse/0',exist_ok=True); os.makedirs(out+'/txt',exist_ok=True); [os.remove(f'{out}/images/{n}') for n in os.listdir(out+'/images')]
def bearing(P): return np.degrees(np.arctan2(P[...,0]-EYE[0],P[...,1]-EYE[1]))%360
inz=((bearing(P)>10.5)|(bearing(P)>3)&(np.hypot(P[:,0],P[:,1])>44)&(P[:,1]>38))&(bearing(P)<60.5)&(np.hypot(P[:,0],P[:,1])>29)&(np.linalg.norm(P-EYE,axis=1)<215); V=[]; look=[]
AN,NA=np.zeros((len(sp),3)),np.zeros(len(sp))          # what the November photos, evened out, show at each point
def tone(x_,y_,sl):          # level, contrast, strength of colour, gentle slope: as strong as the other's, not only what they share (a pixel's shift would make it pale)
    M=np.eye(3); T=np.zeros(3); L_=np.zeros(2)
    if len(x_)<2500: return M,T,L_
    for ch in range(3):
        ww=np.ones(len(x_)); c=1.; q=np.zeros(2); mid=np.median(sl,0)
        for it in range(25):
            m=lambda v:(v*ww).sum()/ww.sum(); sx,sy=np.sqrt(m((x_[:,ch]-m(x_[:,ch]))**2)),np.sqrt(m((y_[:,ch]-m(y_[:,ch]))**2)); c=np.clip(sy/max(sx,.03),.5,1.7); r=y_[:,ch]-c*x_[:,ch]
            if ch==0: F=np.c_[np.ones(len(r)),sl-mid]; cf=np.linalg.solve((F*ww[:,None]).T@F+np.diag([1e-6,len(r)*.03,len(r)*.03]),(F*ww[:,None]).T@r); q=np.clip(cf[1:],-.5,.5); t0_=cf[0]
            else: t0_=m(r)
            ww=1/(1+((r-t0_-((sl-mid)@q if ch==0 else 0))/.5)**2)
        M[ch,ch]=c; T[ch]=t0_-(mid@q if ch==0 else 0)
        if ch==0: L_=q
    return M,T,L_
def render(sel,R,C,f): I=np.zeros((1,h//2,w//2,3),np.float32); Z=np.zeros((1,h//2,w//2),np.float32); near_keep.pictures(g['enu'][sel],g['cov6'][sel],g['opacity'][sel],rgb[sel],R[None].copy(),(-R@C)[None].copy(),f/2,w/4,h/4,w//2,h//2,np.array([0.,0,0]),I,Z,False); return I[0],Z[0]
def splash(R,C,f):          # the new surface in this view: how far, at half size
    x=(sp-C)@R.T; zc=x[:,2]; k=zc>3; u,v,q=x[k,0]/zc[k]*f/2+w/4,x[k,1]/zc[k]*f/2+h/4,zc[k]; r=np.clip(np.ceil(ss[k]*.75*f/2/q),1,7).astype(int); m=(u>-8)&(v>-8)&(u<w//2+8)&(v<h//2+8); u,v,q,r=u[m].astype(int),v[m].astype(int),q[m],r[m]; D=np.full((h//2,w//2),1e9,np.float32)
    for rr in np.unique(r):
        i=np.flatnonzero(r==rr); A=np.full((h//2,w//2),1e9,np.float32); uu,vv=u[i].clip(0,w//2-1),v[i].clip(0,h//2-1); np.minimum.at(A,(vv,uu),q[i].astype(np.float32)); D=np.minimum(D,cv2.erode(A,np.ones((2*rr+1,2*rr+1),np.uint8)))
    D[D>1e8]=0; return D
for q in sys.argv[5:]:
    n,t=q.split('@',1); c_=1
    if 'x' in t: t,c_=t.split('x'); c_=int(c_)
    C=np.asarray(s.L[n][2],float)
    if t[0]=='@': e,n_,u,f=[float(v) for v in t[1:].split(',')]; R=aim(C,to=(e,n_,u))
    else: b,e,f=[float(v) for v in t.split(',')]; R=aim(C,b=b,e=e)
    D=dirs(R,f,w,h); im,ok=s.cut(n,D,fout=f,soft=not n.startswith('pano')); s.im.clear(); J=im.astype(int); B,G_,Rr=J[...,0],J[...,1],J[...,2]; lum=.11*B+.59*G_+.3*Rr; sk=((B>Rr+6)&(lum>105)|(lum>215)&(B>=Rr-3))&ok; sk=cv2.morphologyEx(sk.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); lab=cv2.connectedComponents(sk,connectivity=4)[1]; first=np.argmax(ok,0); top={int(lab[min(first[x]+3,h-1),x]) for x in range(0,w,4) if ok[:,x].any()}-{0}; sky=np.isin(lab,list(top))&(D[...,2]>-.012)&(not n.startswith('c09'))
    wet=water(s,n,D,im); I,Z=render(np.ones(len(P),bool),R,C,f); If,Zf=render(~inz,R,C,f); S_=splash(R,C,f)
    # colours: this photo against today's scene, where that is good
    X,Y=np.meshgrid((np.arange(w//2)+.5-w/4)/(f/2),(np.arange(h//2)+.5-h/4)/(f/2)); Q=np.stack([X*Z,Y*Z,Z],-1)@R+C; hs=cv2.resize(sky.astype(np.uint8),(w//2,h//2),interpolation=cv2.INTER_NEAREST)>0; ho=cv2.resize(ok.astype(np.uint8),(w//2,h//2),interpolation=cv2.INTER_NEAREST)>0; bq=bearing(Q); rq=np.linalg.norm(Q-EYE,axis=-1); bad=(bq>2)&(bq<41)&(rq>33); m=(Z>1.5)&ho&~hs&((n[0]=='c')|~bad); m=cv2.erode(m.astype(np.uint8),np.ones((9,9),np.uint8))>0; a=dec(cv2.resize(im,(w//2,h//2),interpolation=cv2.INTER_AREA)[...,::-1].astype(np.float64)/255); bl=lambda v:cv2.GaussianBlur(v,(0,0),5); A,Bb=fwd(bl(a))@TO.T,fwd(bl(dec(np.clip(I,0,255).astype(np.float64)/255)))@TO.T; ys,xs=np.nonzero(m); k=np.random.default_rng(0).permutation(len(ys))[:60000]; ys,xs=ys[k],xs[k]; x_,y_=A[ys,xs],Bb[ys,xs]; sl=np.stack([X[ys,xs],Y[ys,xs]],1); how='today\'s scene'
    # the points of the new surface that this view shows
    x=(sp-C)@R.T; zc=np.maximum(x[:,2],.1); uu,vv=(x[:,0]/zc*f/2+w/4).astype(int),(x[:,1]/zc*f/2+h/4).astype(int); kk=(x[:,2]>3)&(uu>2)&(vv>2)&(uu<w//2-3)&(vv<h//2-3); ix=np.flatnonzero(kk); uu,vv=uu[ix],vv[ix]; fo=(Zf>0)&(Zf<S_-np.maximum(1.,.03*S_)); kk=(np.abs(S_[vv,uu]-zc[ix])<.012*zc[ix]+.02)&ho[vv,uu]&~hs[vv,uu]&~fo[vv,uu]; ix,uu,vv=ix[kk],uu[kk],vv[kk]; fine=fwd(cv2.GaussianBlur(a,(0,0),2.))@TO.T
    if n[0]!='c':
        kk=NA[ix]>0; i_=ix[kk]
        if len(i_)>2500: x_,y_=fine[vv[kk],uu[kk]],AN[i_]/NA[i_][:,None]; sl=np.stack([X[vv[kk],uu[kk]],Y[vv[kk],uu[kk]]],1); how='the November photos on the cliff'
    M,T,L_=tone(x_,y_,sl)
    fx,fy=(D@R.T)[...,0],(D@R.T)[...,1]; fz=(D@R.T)[...,2]; full=fwd(dec(im[...,::-1].astype(np.float64)/255))@TO.T; full=full*np.diag(M)+T; box=(np.percentile(sl,[1,99],0) if len(sl) else np.zeros((2,2))); full[...,0]+=(fx/fz).clip(box[0,0],box[1,0])*L_[0]+(fy/fz).clip(box[0,1],box[1,1])*L_[1]; ot=enc(inv(full@BACK.T)).clip(0,1)*255; after=cv2.resize(ot.astype(np.float32),(w//2,h//2),interpolation=cv2.INTER_AREA)
    fa=fine*np.diag(M)+T; fa[...,0]+=X.clip(box[0,0],box[1,0])*L_[0]+Y.clip(box[0,1],box[1,1])*L_[1]
    if n[0]=='c' and not n.startswith('c096'): AN[ix]+=fa[vv,uu]; NA[ix]+=1
    kk=NA[ix]>0; dz=np.median(np.abs(enc(inv(fa[vv[kk],uu[kk]]@BACK.T))-enc(inv((AN[ix[kk]]/NA[ix[kk]][:,None])@BACK.T))))*255 if kk.sum()>500 else np.nan; lv=np.median(enc(inv(fa[vv,uu]@BACK.T)))*255 if len(ix) else np.nan
    d0,d1=(np.median(np.abs(cv2.GaussianBlur(v.astype(np.float32),(0,0),5)[ys,xs]-cv2.GaussianBlur(I.clip(0,255),(0,0),5)[ys,xs])) if len(ys) else 0 for v in (cv2.resize(im,(w//2,h//2),interpolation=cv2.INTER_AREA)[...,::-1],after))
    # masks
    k3=np.ones((3,3),np.uint8); fore=(Zf>0)&((S_==0)|(Zf<S_-np.maximum(1.,.03*S_))); fore=cv2.dilate(cv2.morphologyEx(fore.astype(np.uint8),cv2.MORPH_OPEN,k3),np.ones((5,5),np.uint8))>0; cov=cv2.morphologyEx((S_>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0; teach=cv2.resize((cov&~fore).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0; opn=cv2.erode((sky&ok).astype(np.uint8),k3)>0; near_=cv2.resize(fore.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0; opn&=~near_; teach&=cv2.erode((ok&~sky).astype(np.uint8),k3)>0; teach&=~(cv2.dilate(wet.astype(np.uint8),np.ones((5,5) if n=='panob' else (9,9),np.uint8))>0); away=cv2.dilate(cv2.resize((S_>0).astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST),np.ones((25,25),np.uint8))>0; sharp=n in ('panob','c0011','o0188'); opn|=(cv2.erode(wet.astype(np.uint8),k3)>0 if sharp else wet&~away)&ok&~near_; no=blind(n,D); opn&=~no; teach&=~no; teach&=~opn
    for j in range(c_): nm=f'A_{n.upper()}_{j}.JPG'; cv2.imwrite(f'{out}/images/{nm}',ot.round().astype(np.uint8)[...,::-1],[1,97]); V.append((nm,R,C,f,np.packbits(opn),np.packbits(~opn&~teach)))
    print(f'{n} against {how}: on the cliff {dz:.1f} grey levels off the November photos (level {lv:.0f}); contrast {M[0,0]:.2f}, level {T[0]:+.2f}, colour {M[1,1]:.2f} {M[2,2]:.2f}, slope {L_.round(2)}; grey levels off today\'s scene {d0:.1f} -> {d1:.1f} ({len(ys)} places); teaches {teach.mean():.0%}, sky {opn.mean():.0%}; {time.time()-t0:.0f} s',flush=True)
    r=(480,357); o=cv2.resize(ot.astype(np.uint8)[...,::-1],r,interpolation=cv2.INTER_AREA).astype(float); tt=cv2.resize(teach.astype(np.uint8),r)>0; oo=cv2.resize(opn.astype(np.uint8),r)>0; o2=o.copy(); o2[~tt]=o2[~tt]*.35; o2[oo]=[120,60,60]; ii=cv2.resize(I.clip(0,255).astype(np.uint8)[...,::-1],r,interpolation=cv2.INTER_AREA); o3=o.astype(np.uint8); cv2.putText(o3,n,(6,20),0,.6,(0,255,255),2); look.append(np.vstack([o3,ii,o2.astype(np.uint8)]))
V.sort(key=lambda v:v[0]); open(f'{out}/txt/cameras.txt','w').write(''.join(f'{i} PINHOLE {w} {h} {v[3]} {v[3]} {w/2} {h/2}\n' for i,v in enumerate(V,1))); L=''
for i,v in enumerate(V,1): e=pycolmap.Rotation3d(v[1]).quat; t=-v[1]@(v[2]+ctr); L+=f'{i} {e[3]} {e[0]} {e[1]} {e[2]} {t[0]} {t[1]} {t[2]} {i} {v[0]}\n\n'
open(f'{out}/txt/images.txt','w').write(L); q=sp[np.random.default_rng(0).permutation(len(sp))[:2000]]; open(f'{out}/txt/points3D.txt','w').write(''.join(f'{i} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} 128 128 128 .5\n' for i,v in enumerate(q+ctr,1))); r=pycolmap.Reconstruction(); r.read_text(f'{out}/txt'); r.write_binary(f'{out}/sparse/0'); np.savez(f'{out}/views.npz',names=[v[0] for v in V],R=np.array([v[1] for v in V]),C=np.array([v[2] for v in V]),f=np.array([v[3] for v in V]),ctr=ctr,size=(w,h)); np.savez(f'{out}/bits.npz',open=np.stack([v[4] for v in V]),other=np.stack([v[5] for v in V]))
while len(look)%7: look.append(np.zeros_like(look[0]))
cv2.imwrite(out+'/look.jpg',np.vstack([np.hstack(look[k:k+7]) for k in range(0,len(look),7)]),[1,85]); print(len(V),'views;',round(time.time()-t0),'s')

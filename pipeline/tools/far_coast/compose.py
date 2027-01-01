"""Main shore (M), promontory (F2), bank (F1) in sunlight: photos where they look, the averaged video elsewhere -> s_<layer>.npz (A linear light, K known)"""
from tone import *; from warp import see
VG=np.load(S+'vig.npz'); VN=[str(n) for n in VG['names']]; b,e=grid(*BOX); H,W=b.shape; LD={l:np.load(S+f'l_{l}.npz')['D'] for l in ('M','F1','F2')}; LEVEL=2**-.2
def photo2(n,L):
    D=LD[L]; q,ok=see(n,D=D); X3=toF(toL(V0)+dirs(b,e)*D[...,None]); R,C,o,f=cam(n); x,y=project(X3-C,R,o); r=np.nan_to_num(np.hypot(x-1999.5,y-1499.5)/2500.,nan=1.); i=VN.index(n); g=2**-(VG['G'][i][None,None]+VG['V'][0]*(r**2)[...,None]+VG['V'][1]*(r**4)[...,None])
    return (lin(q/255.)*T[NAMES.index(n)][::-1]*g*LEVEL).astype(np.float32),cv2.erode(ok.astype(np.uint8),np.ones((7,7),np.uint8))>0
blur=lambda q,sx,sy:cv2.GaussianBlur(q.astype(np.float32),(0,0),sigmaX=sx,sigmaY=sy)
def spread(f,m,steps=((10,4),(40,10),(160,30),(600,80))):          # a smooth field known only inside m, carried on outside it
    out=None
    for sx,sy in reversed(steps):
        w=blur(m,sx,sy); v=np.dstack([blur(f[...,i]*m,sx,sy) for i in range(f.shape[2])])/np.maximum(w,1e-6)[...,None]; k=np.clip(w/.25,0,1)[...,None]; out=v if out is None else out*(1-k)+v*k
    return out
def lay(a,ma,p,mp,win=41): m=ma&mp; f=shift(p,a,m,win=win); f=spread(f,m).astype(np.float32); return np.maximum(put(a,f),0),put(ma.astype(np.float32),f)>.98,f
hf=lambda q:(lambda g:cv2.GaussianBlur(g,(0,0),.6)-cv2.GaussianBlur(g,(0,0),1.8))(np.log(np.maximum(q,.01)).mean(-1).astype(np.float32))
def crisp(a,p,m):          # as crisp as the photo where both show the same
    want=np.sqrt(np.mean(hf(p)[m]**2)); best=0
    for s in np.arange(0,2.6,.1):
        q=np.maximum(a+s*(a-cv2.GaussianBlur(a,(0,0),1.1)),0)
        if np.sqrt(np.mean(hf(q)[m]**2))>want: break
        best=s
    q=np.maximum(a+best*(a-cv2.GaussianBlur(a,(0,0),1.1)),0); print('   crisper by %.1f (%.3f of %.3f)'%(best,np.sqrt(np.mean(hf(a)[m]**2)),want)); lo=cv2.erode(a,np.ones((3,3)))*.8; hi=cv2.dilate(a,np.ones((3,3)))*1.2; return np.clip(q,lo,hi)
edge=lambda x,a,c:np.clip((x-a)/(c-a),0,1)          # 0 before a, 1 after c
poly=lambda pts:np.interp(b,[p[0] for p in pts],[p[1] for p in pts])
def water(q): return (q[...,0]>1.3*q[...,2])&(q[...,0]>.03)
if __name__=='__main__':
    P={(n,l):photo2(n,l) for n,l in (('0269','M'),('0234','M'),('0233','M'),('0269','F2'),('0268','F2'),('0234','F1'),('0233','F1'))}; V={k:vid(k) for k in ('M_f051','M_f070','M_f084','F2_f049','F1_f064')}
    # colours of the video, learnt only where both lie in the sun
    Xs,Ys=[],[]
    for v_,(n,l),box in (('M_f051',('0234','M'),(34,42,-1.,1.6)),('M_f051',('0269','M'),(34,49,-1.,.8)),('F2_f049',('0269','F2'),(18.5,33,-1.,.8)),('F1_f064',('0234','F1'),(56,65.8,-1.2,.5)),('F1_f064',('0233','F1'),(56,67.3,-1.2,.5))):
        x,y=pairs(*V[v_],*P[n,l],box); k=np.random.default_rng(1).choice(len(x),min(len(x),9000),replace=False); Xs.append(x[k]); Ys.append(y[k])
    K,_=fit(np.concatenate(Xs),np.concatenate(Ys)); [print('left over (stops b g r)',np.log2(apply(x,K)/y).mean(0).round(2),'spread',np.median(np.abs(np.log2(apply(x,K)/y)),0).round(2)) for x,y in zip(Xs,Ys)]; np.savez(S+'tone2.npz',K=K)
    V={k:(apply(a,K),m) for k,(a,m) in V.items()}
    def light(a,ma,p,mp,keep,sx=45,sy=9):          # the video in the photos' light, slowly changing field; carried on past them
        m=(ma&mp&keep).astype(np.float32); w=blur(m,6,3); la=np.log(np.maximum(np.dstack([blur(a[...,i]*m,6,3) for i in range(3)])/np.maximum(w,1e-4)[...,None],.01)); lp=np.log(np.maximum(np.dstack([blur(p[...,i]*m,6,3) for i in range(3)])/np.maximum(w,1e-4)[...,None],.01)); return spread(lp-la,(m>0)&(w>.5),((sx,sy),(3*sx,2*sy),(600,40)))
    # ---- bank
    p,mp=P['0234','F1']; p2,mp2=P['0233','F1']; cut1=b<poly([(-90,65.9),(90,65.9)])-.0; cut1=b<np.interp(e,[-2.4,-1.5,.25,1.4,2.4,3.3],[65.5,66.2,67.,68.,68.5,69.8]); cut2=b<np.interp(e,[-2.4,-1.43,-.3,.45,1.3,2.,3.3],[66.9,67.5,68.,68.2,69.6,70.5,71.5])
    p2,m2,_=lay(p2,mp2&cut2,p,mp&cut1); w1=cv2.GaussianBlur((mp&cut1).astype(np.float32),(0,0),1)*(1-edge(b,np.interp(e,[-2.4,3.3],[64.2,67.]),np.interp(e,[-2.4,3.3],[65.3,68.5]))); A=p*w1[...,None]+p2*(1-w1)[...,None]; mA=(mp&cut1)|m2
    v_,mv=V['F1_f064']; v_,mv,_=lay(v_,mv,A,mA); z=light(v_,mv,A,mA,(b>52)&(e<1.1)&~water(A)&~water(v_)); v_=v_*np.exp(z); v_=crisp(v_,A,mA&mv&(b>54)&(e<.5)&(e>-1.3)); w=cv2.GaussianBlur(m2.astype(np.float32),(0,0),1)*(1-edge(b,np.interp(e,[-2.4,3.3],[65.9,69.5]),np.interp(e,[-2.4,3.3],[66.8,71.]))); w=np.maximum(w,w1); F=A*w[...,None]+v_*(1-w)[...,None]; np.savez(S+'s_F1.npz',A=F.astype(np.float16),K=(w>.5)|mv)
    # ---- promontory
    p,mp=P['0269','F2']; v_,mv=V['F2_f049']; v_,mv,_=lay(v_,mv,p,mp); z=light(v_,mv,p,mp,(b>17)&(b<50)&~water(p)&~water(v_)); v_=v_*np.exp(z); v_=crisp(v_,p,mp&mv&(b>18)&(b<33)&(e<.7)&(e>-.7)); top=np.where(mp.any(0),BOX[3]-mp.argmax(0)/40.,-9); w=edge(top[None]-e,.06,.3)*mp; w=np.where(mv,w,mp); F=p*w[...,None]+v_*(1-w)[...,None]; np.savez(S+'s_F2.npz',A=F.astype(np.float16),K=mp|mv)
    # ---- main shore
    q9,m9=P['0269','M']; p,mp=P['0234','M']; p3,m3=P['0233','M']; mp&=cut1&(b>32.9); m3&=cut2&(b>42); q9,m9,_=lay(q9,m9,p,mp); p3,m3,_=lay(p3,m3,p,mp)
    w4=mp*edge(b,33.,34.2)*(1-edge(b,np.interp(e,[-2.4,3.3],[64.2,67.]),np.interp(e,[-2.4,3.3],[65.3,68.5]))); A=p*w4[...,None]; wa=w4.copy(); k=np.where(m3,1-wa,0)*(b>50)*(1-edge(b,68.7,70.3)); A+=p3*k[...,None]; wa+=k; top=np.where(m9.any(0),BOX[3]-m9.argmax(0)/40.,-9); k=np.where(m9&(b<40),(1-wa)*edge(top[None]-e,.06,.3),0); A+=q9*k[...,None]; wa+=k
    bank=poly([(50,-.3),(52,.15),(54,.42),(57,.5),(62,.72),(66,.9),(70,1.08),(75,1.3),(80,1.6),(84,1.85),(97,2.6)])          # above the bank's edge the photos, from there down the video, which looks over it
    low=edge(b,50,52.)*(1-edge(e,bank+.06,bank+.2)); wa*=1-low; A*=(1-low)[...,None]; ref=A/np.maximum(wa,1e-3)[...,None]; mr=wa>.97; out=np.zeros_like(A); outr=np.zeros_like(A); wv=np.zeros((H,W),np.float32); D=LD['M']
    for k_,lo,hi,l2,h2 in (('M_f051',-90,-89,62,65),('M_f070',62,65,84,87),('M_f084',84,87,120,121)):
        v_,mv=V[k_]; v_,mv,_=lay(v_,mv,ref,mr,win=65); keep=~water(ref)&~water(v_)&(b>30)&(b<70.5); z=light(v_,mv,ref,mr,keep)
        # past the photos: the same light by distance (cloud shade lies on everything farther than about 1 km)
        s=mr&mv&keep&(b>62)&(b<69.5); ld=np.log(D); bins=np.linspace(np.log(700),np.log(3200),12); zz=np.array([z[s&(ld>=x0)&(ld<x1)].mean(0) if (s&(ld>=x0)&(ld<x1)).sum()>60 else [np.nan]*3 for x0,x1 in zip(bins[:-1],bins[1:])]); c_=(bins[:-1]+bins[1:])/2; g=np.isfinite(zz[:,0]); hb=edge(e-bank,.04,.26); lo_=np.log(850.)*(1-hb)+np.log(2100.)*hb; far=np.dstack([np.interp(lo_,c_[g],zz[g,i]) for i in range(3)]) if g.any() else z
        t_=edge(b,66.5,70.)[...,None]; z=z*(1-t_)+far*t_; raw=v_.copy(); v_=v_*np.exp(z); top_=np.array([.50,.48,.52],np.float32); sc=lambda q:np.where(q>top_,top_+.1*np.tanh((q-top_)/.25),q); v_=np.where((b>66)[...,None],v_*(1-edge(b,66,70))[...,None]+sc(v_)*edge(b,66,70)[...,None],v_).astype(np.float32); v_=crisp(v_,ref,mr&mv&(b>36)&(b<66)&(e>.9)&(e<2.3)); w=mv*edge(b,lo,hi)*(1-edge(b,l2,h2)); w=w*np.maximum(1-wv,0) if k_!='M_f051' else w; out+=v_*w[...,None]; outr+=raw*w[...,None]; wv+=w; print(k_,'light by distance (stops)',[(int(np.exp(x)),np.round(v/np.log(2),2).tolist()) for x,v in zip(c_[g],zz[g])][::3])
    car=(b>80.35)&(b<81.25)&(e>1.3)&(e<1.52); cm=cv2.GaussianBlur(car.astype(np.float32),(0,0),1.5)[...,None]; out/=np.maximum(wv,1e-3)[...,None]; out=out*(1-cm)+np.roll(out,44,1)*cm; F=A+out*(1-wa)[...,None]; known=(wa>.97)|(wv>.97); np.savez(S+'s_M.npz',A=F.astype(np.float16),K=known); np.savez(S+'s_Mraw.npz',A=(outr/np.maximum(wv,1e-3)[...,None]).astype(np.float16)); print('main known',known.mean().round(3))

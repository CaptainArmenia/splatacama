"""The two farthest layers: the mountains behind everything (S, 25 km) and the island (E, 9.5 km), by how much darker than the sky behind them the photos show them; that share of the scene's own sky -> c_S, c_E"""
from cut import *; from true import true
SKY=np.array([[22,160,196,229],[40,163,197,229],[46,168,202,232],[52,176,208,236],[58,181,211,237],[64,188,214,238],[70,190,216,239],[76,189,216,239],[82,190,217,240],[97,191,218,241]],float)          # the page's sky over its horizon there, r g b
WEST=np.array([[-84,254,254,254],[-75,253,254,254],[-70,247,251,252],[-65,237,245,250],[-60,222,235,248],[-55,204,225,243]],float)
def own(t): return lin(np.dstack([np.interp(b,t[:,0],t[:,i]) for i in (3,2,1)])/255.).astype(np.float32)
bil=lambda A,x,y:cv2.GaussianBlur(A,(0,0),sigmaX=x,sigmaY=y)
if __name__=='__main__':
    far=lambda n:(lambda p:(lin(p[...,:3]/255.).astype(np.float32),cv2.erode((p[...,3]>0).astype(np.uint8),np.ones((7,7),np.uint8))>0))(cv2.imread(S+f'w/far_{n}.png',-1))
    acc=np.zeros((H,W,3),np.float32); N=np.zeros((H,W),np.float32)
    for ns,x0,x1 in ((('f045','f053','f061'),25.5,38),(('f067','f073','f080','f088'),69,97)):
        for n in ns: A,m=far(n); w=m*(b>x0)*(b<x1); acc+=A*w[...,None]; N+=w
    A=acc/np.maximum(N,1e-3)[...,None]; sky=np.nanmedian(np.where((N>.5)[Y(3.5):Y(2.95)][...,None],A[Y(3.5):Y(2.95)],np.nan),0); ok=np.isfinite(sky[:,0]); print('sky known',[(round(float(B[q[0]]),2),round(float(B[q[-1]]),2)) for q in np.split(np.flatnonzero(ok),np.flatnonzero(np.diff(np.flatnonzero(ok))>1)+1)])
    sky=np.stack([gaussian_filter1d(np.interp(np.arange(W),np.flatnonzero(ok),sky[ok,i]),40) for i in range(3)],-1).astype(np.float32); R=A/np.maximum(sky[None],.05)          # share of the sky
    I=(np.log2(np.maximum(bil(R,3,1.2),.05)).mean(-1)*100+300).astype(np.float32)
    gW=np.interp(B,[26,28,29,30.8,32,33,34.1,35,36.5],[1.5,1.8,1.95,2.03,1.9,1.83,2.06,1.95,1.9]); gE=np.interp(B,[69.5,71.4,72.2,73,74.2,76,77.5,79.5,81,82.5,84,85.2,87.2,88.3,89.3,91,92.2,93.6,95,97],[1.7,1.75,1.87,1.72,1.7,1.87,2.02,1.93,2.28,2.2,2.33,2.56,2.58,2.38,2.28,2.37,2.3,2.08,2.1,2.05]); a=np.zeros((H,W),np.float32); O=np.full(W,-1.)
    for g,x0,x1 in ((gW,27.,36.3),(gE,71.,96.4)):
        o=line(I,g,.16,x0,x1,2,5); k=o>=0; O[k]=gaussian_filter1d(o[k].astype(float),2.5); print('crest',[(v,round(float(BOX[3]-(O[X(v)]+.5)/40),2)) for v in np.arange(np.ceil(x0),x1,1.)])
    k=O>=0; a[:,k]=np.clip((np.arange(H)[:,None]-O[k][None])/3.4+.5,0,1); a*=edge(b,27.,28.)*(1-edge(b,35.6,36.3))+edge(b,71.,71.8)*(1-edge(b,94.6,96.4))
    oM=np.load(S+'line_M.npz')['o'].astype(float); oM=np.where(oM>=0,oM,H); yy=np.arange(H)[:,None]; near=np.interp(B,[26,28,30,32,33.4,34.4,35.2,36.3,70,80,86,90,91.6,97],[1.9,1.72,1.68,1.66,1.7,1.84,1.98,2.1,1.7,1.77,1.78,1.8,1.98,2.02]); core=((yy>=O[None]+2.5)&(e>near[None])&(O[None]>=0)&(N>.5)).astype(np.float32); Rs=np.ones_like(R); have=np.zeros((H,W),np.float32)          # only what is mountain and nothing nearer
    for sx,sy in ((160,40),(45,14),(7,2.2)): w=cv2.GaussianBlur(core,(0,0),sigmaX=sx,sigmaY=sy,borderType=cv2.BORDER_CONSTANT); q=cv2.GaussianBlur(R*core[...,None],(0,0),sigmaX=sx,sigmaY=sy,borderType=cv2.BORDER_CONSTANT)/np.maximum(w,1e-9)[...,None]; k_=np.clip(w/.08,0,1)[...,None] if sx<160 else (w>1e-7)[...,None].astype(np.float32); Rs=Rs*(1-k_)+q*k_
    Rs=np.minimum(bil(Rs,4,1.5),1.); c=Rs*own(SKY); np.savez(S+'c_S.npz',A=c.astype(np.float16),a=a.astype(np.float32)); print('share of the sky (b,g,r)',[(v,Rs[int(O[X(v)])+8,X(v)].round(2).tolist()) for v in (29,31,34,73,77,82,86,90,94)])
    # ---- the island: two stitched pieces, each moved to where the elevation data has it
    J=-65.4; foot=-.11; q=np.zeros((H,W,3),np.float32); rel=np.zeros((H,W,3),np.float32); ramp=lambda x,a,c:np.clip((x-a)/(c-a),0,1)
    k0=1-(1-.904)*ramp(B,-73.5,J); k1=1.0-.0*ramp(B,J,-61.5)          # the two halves' heights, so that they meet
    for n,sh,m,k_ in (('T0',.3,B<J,k0),('T1',1.4,B>=J,k1)):
        P,_,_,_=true(n,b+sh,foot+(e-foot)/k_[None]+.012); P=lin(P/255.).astype(np.float32); sk=np.stack([gaussian_filter1d(np.median(P[Y(1.9):Y(1.15),:,i],0),12) for i in range(3)],-1); xs=np.flatnonzero(m); rel[:,xs]=P[:,xs]/np.maximum(sk[None,xs],.03)
    x=X(J); g=np.log2(np.maximum(bil(rel,1,2),.05)); step=(g[:,x+4:x+24].mean(1)-g[:,x-24:x-4].mean(1)); step=gaussian_filter1d(step,5,axis=0)*np.clip((e[:,x]-foot)/.1,0,1)[:,None]; u=(np.arange(W)-x)/60.; f=np.where(u<0,.5*np.exp(u*1.),-.5*np.exp(-u*1.)); rel*=2**(step[:,None]*f[None,:,None])
    Ls=(np.sqrt(np.clip(rel/1.4,0,1))*255).astype(np.uint8); den=cv2.fastNlMeansDenoisingColored(Ls[Y(1.3):Y(-.3),X(-80):X(-58)],None,4,6,3,15).astype(np.float32); rel[Y(1.3):Y(-.3),X(-80):X(-58)]=(den/255)**2*1.4
    np.savez(S+'isle_rel.npz',A=(rel*.6).astype(np.float16))
    # its edge: darker than the sky; above the sea
    I=(np.sqrt(np.clip(rel,0,2))*180).mean(-1).astype(np.float32); ii=np.load(S+'isle2.npz'); gs=np.interp(B,ii['bb'],np.maximum(ii['a'],-.1)); oE=line(I,gs,.2,-78.6,-60.15,5,3); aE=matte(I,oE,-78.6,-60.15,up=(4,10),dn=(3,9),above=6,below=3,lo=.3,hi=.75); aE=whole(aE,(yy>=oE[None]+3)&(oE[None]>=0)&(e>foot)); aE*=np.clip((e-foot)/.03+.5,0,1)*(b>-78.7)*(b<-60.1)
    hz=.24; c=(hz+(1-hz)*np.minimum(rel,1.15))*own(WEST); c=bleed(c,np.where(e<foot+.03,0,aE)); np.savez(S+'c_E.npz',A=c.astype(np.float16),a=aE.astype(np.float32)); np.savez(S+'line_back.npz',S=O,E=oE)
    print('island: share of the sky',[(v,(c/own(WEST))[Y(.3),X(v)].round(2).tolist()) for v in (-77,-74,-70,-66,-65,-62)])
    # ---- a look: mountains and island before the page's own sky
    for n,(al,cl,S_) in {'S':(a,np.load(S+'c_S.npz')['A'].astype(np.float32),SKY),'E':(aE,c,WEST)}.items(): np.savez(S+f'see_{n}.npz',A=np.where((e<-.105)[...,None],np.array([.25,.1,.03],np.float32),cl*al[...,None]+own(S_)*(1-al[...,None])).astype(np.float16))

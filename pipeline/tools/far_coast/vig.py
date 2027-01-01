"""How much the photos darken towards their edges, and each one's own exposure: from what several show of the same slopes -> vig.npz"""
from mix import *; from warp import see; from scipy.optimize import least_squares
NS=['0269','0268','0267','0266','0265','0264','0234','0233','0232','0347','0378']; L={'M':np.load(S+'l_M.npz')['D'],'F1':np.load(S+'l_F1.npz')['D'],'F2':np.load(S+'l_F2.npz')['D']}; b,e=grid(*BOX)
def rad(n,D): X3=toF(toL(V0)+dirs(b,e)*D[...,None]); R,C,o,f=cam(n); x,y=project(X3-C,R,o); return np.hypot(x-1999.5,y-1499.5)/2500.
# blocks of 1 by .2 degrees: F2 left of 31, M between 34 and 50 and above the bank, F1 the bank
blocks=[('F2',v,h) for v in np.arange(15,31,1.) for h in np.arange(-.9,1.1,.2)]+[('M',v,h) for v in np.arange(34,49,1.) for h in np.arange(-.9,2.6,.2)]+[('M',v,h) for v in np.arange(50,69,1.) for h in np.arange(1.,2.4,.2)]+[('F1',v,h) for v in np.arange(55,67,1.) for h in np.arange(-1.2,.5,.2)]
val=np.full((len(NS),len(blocks),3),np.nan); rr=np.full((len(NS),len(blocks)),np.nan)
def one(i):
    n=NS[i]; out={}
    for l,D in L.items(): q,ok=see(n,D=D); out[l]=((lin(q/255.)*T[NAMES.index(n)][::-1]).astype(np.float32),cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0,rad(n,D))
    for j,(l,v,h) in enumerate(blocks):
        q,m,r=out[l]; s=(slice(Y(h+.2),Y(h)),slice(X(v),X(v+1))); k=m[s]
        if k.mean()<.98: continue
        x=q[s].reshape(-1,3); 
        if (x[:,0]>1.25*x[:,2]).mean()>.05: continue          # water, sky
        if n=='0234' and v>65.5 or n=='0233' and v>66.5 or n in('0347','0378') and v>63: continue
        val[i,j]=np.log2(x.mean(0)); rr[i,j]=np.nanmean(r[s])
with ThreadPoolExecutor(5) as ex: list(ex.map(one,range(len(NS))))
ok=np.isfinite(val[...,0]); use=ok.sum(0)>=2; print('blocks',use.sum(),'per photo',dict(zip(NS,ok[:,use].sum(1))))
Gr=np.empty((len(NS),3)); Vc=np.empty((2,3))
for k in range(3):
    def f(p): g,a=p[:len(NS)],p[len(NS):]; c=val[...,k]-g[:,None]-(a[0]*rr**2+a[1]*rr**4); c=np.where(ok,c,0)[:,use]; n=ok[:,use]; mean=c.sum(0)/n.sum(0); return np.r_[((c-mean)*n).ravel(),g.mean()*10,a*.02]
    r=least_squares(f,np.zeros(len(NS)+2),loss='soft_l1',f_scale=.1); Gr[:,k]=r.x[:len(NS)]; Vc[:,k]=r.x[len(NS):]; z=f(r.x)[:-3]; z=z[z!=0]; print('bgr'[k],'exposures',dict(zip(NS,r.x[:len(NS)].round(2))),'edge: at r=.5 %.2f, .8 %.2f, 1 %.2f'%tuple(r.x[-2]*q**2+r.x[-1]*q**4 for q in (.5,.8,1.)),'left over',np.median(np.abs(z)).round(3))
np.savez(S+'vig.npz',names=NS,G=Gr,V=Vc)

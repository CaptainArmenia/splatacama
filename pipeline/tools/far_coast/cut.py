"""The layers cut out: skyline, edges between them, waterline -> c_<layer>.npz (A linear light with the land's colours carried on past its edge, a opacity)"""
from compose import *; from scipy.ndimage import gaussian_filter1d, median_filter, distance_transform_edt, label
import numba
MM=np.load(S+'s_MM.npz'); M=MM['A'].astype(np.float32); KM=MM['K']; F2=np.load(S+'s_F2.npz')['A'].astype(np.float32); F1=np.load(S+'s_F1.npz')['A'].astype(np.float32); RW=np.load(S+'raw_left.npz'); DM=LD['M']; B=b[0]; E_=e[:,0]; Yf=lambda ev:(BOX[3]-np.asarray(ev))*40-.5; sg=lambda q:(enc(np.clip(q,0,1))*255).astype(np.float32)
@numba.njit
def track(G,lo,hi,step):          # the strongest edge from column to column, at most <step> rows apart
    H,W=G.shape; C=np.full((H,W),-1e9); P=np.zeros((H,W),np.int32); C[lo[0]:hi[0],0]=G[lo[0]:hi[0],0]
    for x in range(1,W):
        for y in range(lo[x],hi[x]):
            v=-1e9; k=y
            for q in range(max(0,y-step),min(H,y+step+1)):
                c=C[q,x-1]-.6*abs(q-y)
                if c>v: v=c; k=q
            C[y,x]=v+G[y,x]; P[y,x]=k
    o=np.empty(W,np.int32); o[-1]=np.argmax(C[:,-1])
    for x in range(W-1,0,-1): o[x-1]=P[o[x],x]
    return o
def line(I,guess,half,x0,x1,step=3,reach=5):          # I brighter above the line than below it
    c=np.cumsum(np.vstack([np.zeros(W),I]),0); H_=I.shape[0]; yy=np.arange(H_); up=lambda a_,b_:(c[np.clip(b_,0,H_)]-c[np.clip(a_,0,H_)])/np.maximum(np.clip(b_,0,H_)-np.clip(a_,0,H_),1)[:,None]; G=up(yy-reach,yy)-up(yy,yy+reach); g=Yf(guess); lo=np.clip(g-half*40,1,H_-2).astype(np.int32); hi=np.clip(g+half*40,2,H_-1).astype(np.int32)+1; s=slice(X(x0),X(x1)); o=np.full(W,-1); o[s]=track(G[:,s].astype(np.float64),lo[s],hi[s],step); return o
def matte(I,o,x0,x1,up=(4,13),dn=(4,13),above=14,below=9,lo=.3,hi=.8):          # opacity near the line from the colours on both sides
    a=np.zeros((H,W),np.float32); xs=np.arange(X(x0),X(x1)); yy=np.arange(H)[:,None]; oo=o[xs][None]; J=I[:,xs]; pick=lambda d0,d1:np.nanmedian(np.where((yy>=oo+d0)&(yy<=oo+d1),J,np.nan),0); sky=pick(-up[1],-up[0]); land=pick(dn[0],dn[1]); sky,land=(median_filter(q,9,mode='nearest') for q in (sky,land)); q=np.clip((sky[None]-J)/np.maximum(sky-land,8)[None],0,1); q=np.clip((q-lo)/(hi-lo),0,1); q=np.where(yy<oo-above,0,np.where(yy>oo+below,1,q)); a[:,xs]=q; return a
def whole(a,core):          # only what hangs together with the land, no thin poles
    k=cv2.morphologyEx((a>.45).astype(np.uint8),cv2.MORPH_OPEN,np.ones((1,3),np.uint8)); l,_=label(k|(core&(a>.45))); ids=np.unique(l[core&(l>0)]); k=np.isin(l,ids[ids>0]); return a*(cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8))>0)
def bleed(A,a,lim=.97):          # the land's own colours past its edge
    k=cv2.erode((a>lim).astype(np.uint8),np.ones((3,3),np.uint8))>0; _,(iy,ix)=distance_transform_edt(~k,return_indices=True); q=A[iy,ix]; q=cv2.GaussianBlur(q,(0,0),1.); return np.where(k[...,None],A,q)
if __name__=='__main__':
    cr=np.load(S+'l_M.npz')['ac']; cr=np.interp(B,B[cr>-5],cr[cr>-5])
    # ---- skyline of the main shore: in the cloudy photo left of 18.9, in the sunlit strip right of it
    I=sg(M)[...,0].copy(); O,U=sg(RW['O'].astype(np.float32))[...,0],sg(RW['U'].astype(np.float32))[...,0]; I[:,B<-19.5]=O[:,B<-19.5]; k=(B>=-19.5)&(B<18.9); I[:,k]=U[:,k]; k=B>=70.3; I[:,k]=sg(np.load(S+'s_Mraw.npz')['A'].astype(np.float32))[...,0][:,k]; I=cv2.GaussianBlur(I,(0,0),.5)
    gs=np.interp(B,[-26.3,-25,-24,-23,-22.3,-21,-19.5],[-.05,.25,.5,.9,1.2,1.1,1.1]); gs=np.where(B<-19.5,gs,cr); o=np.full(W,-1)
    gs=np.where(B>70.2,np.interp(B,[70.2,71,72,73,73.3,73.5,73.7,75,77,78.7,79,79.3,81,82,82.6,82.8,83,84,85,86,87,88,90,91,92,93,94,96],[1.94,1.92,2.0,2.02,2.07,2.12,2.05,2.,2.,2.04,2.1,2.04,2.01,1.99,2.,2.08,2.08,2.08,2.12,2.2,2.3,2.37,2.36,2.38,2.41,2.48,2.55,2.6]),gs)
    for x0,x1,h_,st in ((-26.25,-19.5,.35,4),(-19.5,18.9,.25,3),(18.9,33,.25,3),(33,70.3,.3,4)): q=line(I,gs,h_,x0,x1,st); o[q>=0]=q[q>=0]
    q=line(I,gs,.1,70.3,95.3,3,2); o[q>=0]=q[q>=0]
    a=matte(I,o,-26.25,95.3); a2=matte(I,o,70.3,95.3,up=(4,9),dn=(1,2),above=4,below=1,lo=.35,hi=.8); a[:,X(70.3):X(95.3)]=a2[:,X(70.3):X(95.3)]; a[:,(B<-26.25)]=0
    # ---- waterline of the main shore: blue against red, in the photos; read off by eye where only the cloudy photo looks
    wl=np.interp(B,[-26.3,-25,-22,-19.6,-19.3,-16,-12,-10,-8.75,-8.55,-7.5,-6,-4,-2,0,2.2],[-.12,-.12,-.13,-.13,-.14,-.15,-.16,-.165,-.17,-.33,-.36,-.38,-.42,-.45,-.5,-.52]); np.savez(S+'line_M.npz',o=o,wl=wl); np.savez(S+'c_M0.npz',a=a,I=I)
    cv2.imwrite(S+'cu.png',np.dstack([sg(M),(a*255)[...,None]]).astype(np.uint8)); q=sg(M).astype(np.uint8); xs=np.flatnonzero(o>=0); q[o[xs],xs]=(0,0,255); bg=np.array([235,206,135.]); p=(sg(M)*a[...,None]+bg*(1-a[...,None])).astype(np.uint8)
    for i,(x0,x1) in enumerate(((-27,1),(0,28),(27,55),(54,82),(68,96))): cv2.imwrite(S+f'cu_{i}.png',np.vstack([cv2.resize(z[Y(3.8):Y(-.6),X(x0):X(x1)],None,fx=1.4,fy=1.4,interpolation=cv2.INTER_CUBIC) for z in (q,p)]))

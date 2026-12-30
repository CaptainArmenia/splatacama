# real ground as one large sheet without a seam or a repeat: pieces of the slope the drone measured, seen from above (top.py), each laid where its rim goes best with what lies there, meeting along the line where they differ least.
# sheet.py <hill dir>   -> sand.png (without shrubs: those come as splats), scrub.png (with the small ones: for ground so far off that a shrub is a few pixels). Ends meet: it can be laid side by side. LOOK at both
import sys; sys.path.insert(0,sys.argv[1]); from top import *; from stamp_lib import seam
S=sys.argv[1]; t0=time.time(); z=np.load(S+'/top.npz'); im,a=z['im'].astype(np.float32),z['a']/255.; H,W=a.shape; on=cv2.erode(cv2.morphologyEx((a>.75).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5))),np.ones((5,5)))>0; xx=X0+(np.arange(W)+.5)*PX; yy=(Y1-(np.arange(H)+.5)*PX)[:,None]; s_=lambda v,s:cv2.GaussianBlur(v.astype(np.float32),(0,0),s)
lum=im.mean(-1); gr=(im[...,1]-(im[...,0]+im[...,2])/2)/np.maximum(lum,1); blue=(im[...,2]-im[...,0])/np.maximum(lum,1); loc=s_(lum*on,30)/np.maximum(s_(on,30),1e-2)
field=(xx>-61)&(xx<-12)&(yy>30.5)&(yy<45.5)&~((xx<-22)&(yy>43))&~((xx>-37)&(xx<-26)&(yy>41))&on          # sandy slope with small shrubs: what the terrace looks like in the 360 photo
def big(m,least):          # only pieces of at least so many square metres
    from scipy.ndimage import label as lb; l,n=lb(m); c=np.bincount(l.ravel()); c[0]=0; return (c>=least/PX**2)[l]
green=big(cv2.morphologyEx(((s_(gr,2)>.11)&(s_(lum,2)<.95*loc)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9)))>0,.25); dark=(s_(lum,1.2)<.62*loc); crack=big(s_(lum,2)<.55*loc,.9); rocks=big((s_(blue,2)>-.01)&(np.abs(s_(gr,2))<.03),.03)|big((s_(lum,3)>1.32*loc),.02); red=big((s_((im[...,0]-im[...,1])/np.maximum(lum,1),6)>.16),.1)
grow=lambda m,r:cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))>0
def norm(v,sig=26,soft=.75):          # only what is finer than a metre; the broad colour comes from the place
    n=s_(on,sig); m=np.stack([s_(v[...,k]*on,sig) for k in range(3)],-1)/np.maximum(n,1e-2)[...,None]; return v/np.maximum(m,8)
R=norm(im); mean=np.array([im[field][:,k].mean() for k in range(3)]); print('its mean colour',mean.round(),f'; field {field.sum()*PX*PX:.0f} m2')
def heal(R,ok,seed):          # what is taken out, closed with the ground a few steps away
    rng=np.random.default_rng(seed); R=R.copy(); ok=ok.copy(); hole=field&~ok; lab_=cv2.connectedComponents(hole.astype(np.uint8))[1]; from scipy.ndimage import find_objects as fo; good=ok.copy()
    for k,b_ in enumerate(fo(lab_)):
        M=lab_[b_]==k+1; h,w=M.shape; p=5; y0,x0=b_[0].start,b_[1].start
        if y0<p or x0<p or y0+h+p>=H or x0+w+p>=W: continue
        Mp=np.pad(M,p); ring=cv2.dilate(Mp.astype(np.uint8),np.ones((2*p+1,2*p+1),np.uint8))>0; ring&=~Mp; best=None
        for _ in range(60):
            r=rng.uniform(1.,1.+3.+max(h,w)*PX)/PX; an=rng.uniform(0,2*np.pi); dy,dx=int(r*np.sin(an)),int(r*np.cos(an)); yy0,xx0=y0-p+dy,x0-p+dx
            if yy0<0 or xx0<0 or yy0+h+2*p>=H or xx0+w+2*p>=W: continue
            g_=good[yy0:yy0+h+2*p,xx0:xx0+w+2*p]; m_=ring&ok[y0-p:y0+h+p,x0-p:x0+w+p]
            if g_[Mp|ring].mean()<.97: continue
            c=((R[y0-p:y0+h+p,x0-p:x0+w+p]-R[yy0:yy0+h+2*p,xx0:xx0+w+2*p])[m_]**2).mean() if m_.any() else 1.
            if best is None or c<best[0]: best=(c,yy0,xx0)
        if best is None: continue
        _,yy0,xx0=best; al=cv2.GaussianBlur(Mp.astype(np.float32),(0,0),1.5); al=np.where(Mp,np.maximum(al*1.6,.0).clip(0,1),0)[...,None]; al=np.where(ok[y0-p:y0+h+p,x0-p:x0+w+p][...,None],al,np.where(Mp[...,None],1,0)); w_=(slice(y0-p,y0+h+p),slice(x0-p,x0+w+p)); R[w_]=R[w_]*(1-al)+R[yy0:yy0+h+2*p,xx0:xx0+w+2*p]*al; ok[w_]|=Mp
    return R,ok
def make(R,src,N,B,ov,q,seed,again=.02):          # a sheet of N x N pixels whose ends meet
    rng=np.random.default_rng(seed); step=B-ov; n=N//step; assert n*step==N; F=np.log(np.where(src[...,None],R,1).clip(.15,4)).astype(np.float32); ys,xs=np.nonzero(src); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; F=F[y0:y1,x0:x1]; ok=src[y0:y1,x0:x1]; Fq=cv2.resize(F,None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA); b=B//q; okq=cv2.resize(ok.astype(np.float32),(Fq.shape[1],Fq.shape[0]),interpolation=cv2.INTER_AREA); full=cv2.boxFilter(okq,-1,(b,b),anchor=(0,0),normalize=True,borderType=cv2.BORDER_CONSTANT)>.985; full[Fq.shape[0]-b:]=0; full[:,Fq.shape[1]-b:]=0
    full=full[:Fq.shape[0]-b+1,:Fq.shape[1]-b+1]; print(f'  {full.sum()} places a piece of {B*PX:.1f} m can come from'); O=np.zeros((N,N,3),np.float32); D=np.zeros((N,N),bool); used=np.zeros(full.shape,np.float32); t_=1-np.abs(np.arange(-b+1,b))/b; hat=np.outer(t_,t_)
    for i in range(n):
        for j in range(n):
            iy=np.arange(i*step,i*step+B)%N; ix=np.arange(j*step,j*step+B)%N; cur=O[np.ix_(iy,ix)]; have=D[np.ix_(iy,ix)]; hq=cv2.resize(have.astype(np.float32),(b,b),interpolation=cv2.INTER_AREA); cost=used*again
            if have.any():
                cq=cv2.resize(cur,(b,b),interpolation=cv2.INTER_AREA); M=(hq>.99).astype(np.float32); cost=cost+sum(cv2.matchTemplate(Fq[...,k],cq[...,k],cv2.TM_SQDIFF,mask=M) for k in range(3))/max(3*M.sum(),1)
            c=np.where(full,cost,1e9).ravel(); bst=np.argpartition(c,12)[:12]; bst=bst[c[bst]<1.12*c[bst].min()+1e-3]; p=int(rng.choice(bst)); y,x=p//full.shape[1],p%full.shape[1]; used[max(y-b+1,0):y+b,max(x-b+1,0):x+b]+=hat[max(b-1-y,0):b-1+min(b,used.shape[0]-y),max(b-1-x,0):b-1+min(b,used.shape[1]-x)]; y,x=min(y*q,F.shape[0]-B),min(x*q,F.shape[1]-B); piece=F[y:y+B,x:x+B]
            if have.any():
                edge=np.zeros((B,B),bool); edge[:2]=edge[-2:]=True; edge[:,:2]=edge[:,-2:]=True; both=have&~edge; new=~have; u=seam(cv2.GaussianBlur(((cur-piece)**2).sum(-1),(0,0),1.2).astype(np.float64),new,have&edge) if new.any() else np.zeros((B,B),bool); al=cv2.GaussianBlur(u.astype(np.float32),(0,0),.8)[...,None]; al=np.where(have[...,None],al,1.)
            else: al=1.
            O[np.ix_(iy,ix)]=cur*(1-al)+piece*al; D[np.ix_(iy,ix)]=True
    return np.exp(O)
if __name__=='__main__':
    for nm,src,N,B,ov,q,se in (('sand',field&~grow(green|dark|crack,6)&~grow(rocks|red,4),2048,80,16,4,3),('scrub',field&~grow(green|crack,9)&~grow(rocks|red,4),2048,144,16,4,4)):
        R2,ok2=heal(R,src,se); print(nm,f'{src.sum()*PX*PX:.0f} m2 as they are, {ok2.sum()*PX*PX:.0f} with the holes healed'); w_=(slice(int((64-47)/PX),int((64-29)/PX)),slice(int((-62+64)/PX),int((-11+64)/PX))); v_=np.where(ok2[...,None],R2*mean,0)[w_]; cv2.imwrite(f'{S}/src_{nm}.jpg',np.ascontiguousarray(v_.clip(0,255).astype(np.uint8)[...,::-1])); T=make(R2,ok2,N,B,ov,q,se); np.save(f'{S}/{nm}.npy',(T.clip(.1,3.5)*70).round().astype(np.uint8)); o=(T*mean).clip(0,255).astype(np.uint8)[...,::-1]; cv2.imwrite(f'{S}/{nm}.jpg',o,[1,90]); print(nm,f'{T.std((0,1)).round(3)} rough; {time.time()-t0:.0f} s')

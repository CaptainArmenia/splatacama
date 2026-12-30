"""pieces.py <work> <virtual scene> <folder> <out.npz>   where the 360 photo's stitched pieces lie: patches of all measured pictures, carried over to the 360 photo's place, looked up in it (up to 1.3 degrees off), and the shifts sorted into rigid turns"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; from concurrent.futures import ThreadPoolExecutor
W0,D,fold,outf=sys.argv[1:5]; s=Src(W0); c=np.load(D+'/cameras.npz',allow_pickle=True); N=[str(n)[:-4] for n in c['names']]; q=np.load(D+'/ok.npz'); F,W,H=float(c['F']),int(c['W']),int(c['H']); C=np.asarray(s.L['pano'][2],float); R=aim(C,b=9.,e=-1.); f,w,h=2400.,1500,700; Dr=dirs(R,f,w,h); im,_=s.cut('pano',Dr,soft=False); g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),.8); X_,Y_=np.meshgrid((np.arange(W)+.5-W/2)/F,(np.arange(H)+.5-H/2)/F); np.save(outf.replace('.npz','_pano.npy'),im)
def warp(i):
    n=N[i]; z=np.load(f'{D}/{fold}/{n}.png.npz'); d,co=z['depth'].astype(np.float32),z['cost']; lo,hi=cv2.erode(d,np.ones((3,3))),cv2.dilate(d,np.ones((3,3))); ok=(d>22)&(co<56)&(np.unpackbits(q['ok'][i],axis=-1)>0)&~(np.unpackbits(q['sky'][i],axis=-1)>0)&(hi-lo<.05*d); P=(np.stack([X_*d,Y_*d,d],-1)[ok])@c['R'][i]+c['C'][i]; col=cv2.imread(f'{D}/photos/{n}.png',0).astype(np.float32)[ok]; x=(P-C)@R.T; u=x[:,0]/x[:,2]*f+w/2; v=x[:,1]/x[:,2]*f+h/2; k=(x[:,2]>5)&(u>1)&(v>1)&(u<w-2)&(v<h-2); u,v,z_,col=u[k],v[k],x[k,2],col[k]
    if len(u)<2000: return None
    # nearest wins, in cells of 3 pixels, so that what lies behind does not shine through
    zc=np.full((h//3+2,w//3+2),1e9,np.float32); np.minimum.at(zc,((v/3).astype(int),(u/3).astype(int)),z_); zc=cv2.erode(zc,np.ones((3,3))); kk=z_<1.03*zc[(v/3).astype(int),(u/3).astype(int)]; u,v,z_,col=u[kk],v[kk],z_[kk],col[kk]; iu,iv=u.astype(int),v.astype(int); A=np.zeros((h,w),np.float32); Z=A.copy(); m=A.copy(); np.add.at(A,(iv,iu),col); np.add.at(Z,(iv,iu),z_); np.add.at(m,(iv,iu),1); ww=cv2.GaussianBlur(m,(0,0),1.3); return cv2.GaussianBlur(A,(0,0),1.3)/np.maximum(ww,1e-3),cv2.GaussianBlur(Z,(0,0),1.3)/np.maximum(ww,1e-3),cv2.GaussianBlur(np.minimum(m,1),(0,0),2.)>.12
FM='near/pirca2-05/cliff/mono'
def warpf(n):
    e=np.load(f'{FM}/{n}.npz'); v=np.load(f'{FM}/{n}_fit.npz'); d=v['dist']; h_,w_=d.shape; ff=float(e['f']); xx,yy=np.meshgrid((np.arange(w_)+.5-w_/2)/ff,(np.arange(h_)+.5-h_/2)/ff); r_=np.stack([xx,yy,np.ones_like(xx)],-1); r_/=np.linalg.norm(r_,axis=-1,keepdims=True); k3=np.ones((3,3)); ok=e['ok']&~e['sky']&(d>40)&(cv2.dilate(d,k3)-cv2.erode(d,k3)<.05*d)&(v['free']<14); P=(r_[ok]*d[ok][:,None])@e['R']+e['C']; col=cv2.imread(f'{FM}/{n}.png',0).astype(np.float32)[ok]; x=(P-C)@R.T; u=x[:,0]/x[:,2]*f+w/2; t_=x[:,1]/x[:,2]*f+h/2; k=(x[:,2]>5)&(u>1)&(t_>1)&(u<w-2)&(t_<h-2); u,t_,z_,col=u[k],t_[k],x[k,2],col[k]
    if len(u)<2000: return None
    zc=np.full((h//3+2,w//3+2),1e9,np.float32); np.minimum.at(zc,((t_/3).astype(int),(u/3).astype(int)),z_); zc=cv2.erode(zc,np.ones((3,3))); kk=z_<1.03*zc[(t_/3).astype(int),(u/3).astype(int)]; u,t_,z_,col=u[kk],t_[kk],z_[kk],col[kk]; iu,iv=u.astype(int),t_.astype(int); A=np.zeros((h,w),np.float32); Z=A.copy(); m=A.copy(); np.add.at(A,(iv,iu),col); np.add.at(Z,(iv,iu),z_); np.add.at(m,(iv,iu),1); ww=cv2.GaussianBlur(m,(0,0),1.3); return cv2.GaussianBlur(A,(0,0),1.3)/np.maximum(ww,1e-3),cv2.GaussianBlur(Z,(0,0),1.3)/np.maximum(ww,1e-3),cv2.GaussianBlur(np.minimum(m,1),(0,0),2.)>.12
FN=['o0188','c0011']; N=N+['f_'+n for n in FN]
L=[]; b,r=26,56
def look(i):
    o=warpf(N[i][2:]) if N[i].startswith('f_') else warp(i); l=[]
    if o is None: return N[i],l
    a,Z,full=o
    for y in range(b+r,h-b-r,12):
        for x in range(b+r,w-b-r,12):
            k=full[y-b:y+b,x-b:x+b]
            if k.mean()<.7: continue
            zz=Z[y-b:y+b,x-b:x+b][k]
            if np.percentile(zz,92)>1.13*np.percentile(zz,8): continue
            t=a[y-b:y+b,x-b:x+b]; sd=t[k].std()
            if sd<4: continue
            t=np.where(k,t,t[k].mean()); t=(t-t.mean()).astype(np.float32); cc=cv2.matchTemplate(g[y-b-r:y+b+r,x-b-r:x+b+r],t,cv2.TM_CCOEFF_NORMED); _,v,_,(px,py)=cv2.minMaxLoc(cc)
            if v<.5 or not 0<px<2*r or not 0<py<2*r: continue
            c2=cc.copy(); c2[max(py-6,0):py+7,max(px-6,0):px+7]=-1; fi=lambda p0,p1,p2:0 if abs(p0-2*p1+p2)<1e-9 else .5*(p0-p2)/(p0-2*p1+p2); l.append((x,y,px-r+fi(*cc[py,px-1:px+2]),py-r+fi(*cc[py-1:py+2,px]),v,np.median(zz),i,v-c2.max()))
    return N[i],l
with ThreadPoolExecutor(3) as ex:
    for n,l in ex.map(look,range(len(N))): L+=l; print(n,len(l),'patches,',sum(1 for t in l if t[7]>.08),'clear ones',flush=True)
L=np.array(L); np.savez(outf,L=L,R=R,C=C,M=s.L['pano'][1],f=f,wh=(w,h),names=N)

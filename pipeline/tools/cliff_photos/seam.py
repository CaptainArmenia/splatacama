"""seam.py <work> <virtual scene> <folder> <out.npz>   which stitched piece of the 360 photo each spot belongs to: upper or lower, by which of the two cameras fits the other photos there"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; from concurrent.futures import ThreadPoolExecutor
W0,D,fold,outf=sys.argv[1:5]; s=Src(W0); c=np.load(D+'/cameras.npz',allow_pickle=True); N=[str(n)[:-4] for n in c['names']]; q=np.load(D+'/ok.npz'); F,W,H=float(c['F']),int(c['W']),int(c['H']); pz=np.load(W0+'/pieces.npz'); t2=np.load(W0+'/turns2.npz'); R=pz['R']; f,w,h=2400.,3000,1700; X_,Y_=np.meshgrid((np.arange(W)+.5-W/2)/F,(np.arange(H)+.5-H/2)/F); Dr=dirs(R,f,w,h); use=[i for i,n in enumerate(N) if n in ('o0188','c0011','c0022','c0023','c0024','c0025','o0182','c0974','c0975','c0976')]
def points(i):
    n=N[i]; z=np.load(f'{D}/{fold}/{n}.png.npz'); d,co=z['depth'].astype(np.float32),z['cost']; lo,hi=cv2.erode(d,np.ones((3,3))),cv2.dilate(d,np.ones((3,3))); ok=(d>25)&(co<55)&(np.unpackbits(q['ok'][i],axis=-1)>0)&~(np.unpackbits(q['sky'][i],axis=-1)>0)&(hi-lo<.05*d); return (np.stack([X_*d,Y_*d,d],-1)[ok])@c['R'][i]+c['C'][i],cv2.imread(f'{D}/photos/{n}.png',0).astype(np.float32)[ok]
PT={i:points(i) for i in use}; S={}
def ncc(a,b,m,sg=13):
    g=lambda v:cv2.GaussianBlur(v,(0,0),sg); mm=g(m); ma,mb=g(a*m)/np.maximum(mm,1e-3),g(b*m)/np.maximum(mm,1e-3); va,vb=g(a*a*m)/np.maximum(mm,1e-3)-ma**2,g(b*b*m)/np.maximum(mm,1e-3)-mb**2; cv=g(a*b*m)/np.maximum(mm,1e-3)-ma*mb; return np.where(mm>.45,cv/np.sqrt(np.maximum(va,2)*np.maximum(vb,2)),np.nan)
for k,n in enumerate(('panou','panol')):
    C=s.L[n][2]; im,_=s.cut(n,Dr,soft=False); g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.); cv2.imwrite(outf.replace('.npz',f'_{n}.png'),im); best=[]
    def one(i):
        P,col=PT[i]; x=(P-C)@R.T; u=x[:,0]/x[:,2]*f+w/2; v=x[:,1]/x[:,2]*f+h/2; kk=(x[:,2]>5)&(u>1)&(v>1)&(u<w-2)&(v<h-2); u,v,z_,cc=u[kk],v[kk],x[kk,2],col[kk]; zc=np.full((h//3+2,w//3+2),1e9,np.float32); np.minimum.at(zc,((v/3).astype(int),(u/3).astype(int)),z_); zc=cv2.erode(zc,np.ones((3,3))); kk=z_<1.03*zc[(v/3).astype(int),(u/3).astype(int)]; iu,iv=u[kk].astype(int),v[kk].astype(int); A=np.zeros((h,w),np.float32); m=A.copy(); np.add.at(A,(iv,iu),cc[kk]); np.add.at(m,(iv,iu),1); ww=cv2.GaussianBlur(m,(0,0),1.3); return ncc(g,cv2.GaussianBlur(A,(0,0),1.3)/np.maximum(ww,1e-3),(cv2.GaussianBlur(np.minimum(m,1),(0,0),2.)>.12).astype(np.float32))
    with ThreadPoolExecutor(3) as ex: L=np.stack(list(ex.map(one,use)))
    with np.errstate(all='ignore'): S[k]=np.nanmax(L,0)
    # into the frame of the photo as it was cut at first
    T=t2['R'][k]@R.T; o=np.stack([(np.meshgrid(np.arange(w),np.arange(h))[0]+.5-w/2)/f,(np.meshgrid(np.arange(w),np.arange(h))[1]+.5-h/2)/f,np.ones((h,w))],-1)@T; S[k]=cv2.remap(np.nan_to_num(S[k],nan=-1).astype(np.float32),(o[...,0]/o[...,2]*f+w/2-.5).astype(np.float32),(o[...,1]/o[...,2]*f+h/2-.5).astype(np.float32),cv2.INTER_LINEAR,borderValue=-1)
u,l=S[0],S[1]; know=(np.maximum(u,l)>.35); dif=np.where(know,np.clip(u-l,-.5,.5),0); st=4; dd=dif[::st,::st]; cs=np.cumsum(dd,0); tot=cs[-1]; gain=2*cs-tot          # above the row upper, below it lower
hh,ww=gain.shape; cost=-gain; acc=cost.copy(); bk=np.zeros((hh,ww),np.int16); r=2
for x in range(1,ww):
    p=np.stack([np.roll(acc[:,x-1],j)+.25*abs(j) for j in range(-r,r+1)]); 
    for j in range(-r,r+1):
        if j>0: p[j+r,:j]=1e9
        if j<0: p[j+r,j:]=1e9
    a=p.argmin(0); bk[:,x]=a-r; acc[:,x]=cost[:,x]+p.min(0)
y=int(acc[:,-1].argmin()); seam=np.zeros(ww,int)
for x in range(ww-1,-1,-1): seam[x]=y; y=max(0,min(hh-1,y-bk[y,x]))
row=np.interp(np.arange(w),np.arange(ww)*st+st/2,seam*st+st/2); np.savez(outf,row=row,upper=u.astype(np.float16),lower=l.astype(np.float16)); im=np.load(W0+'/pieces_pano.npy'); o=im.copy(); a=np.where(know[...,None],np.where((u>l)[...,None],np.array([255,120,0]),np.array([0,90,255])),0).astype(np.float32); o=np.where(know[...,None],.55*o+.45*a,o).astype(np.uint8)
for x in range(0,w-4,4): cv2.line(o,(x,int(row[x])),(x+4,int(row[x+4])),(0,255,255),4)
cv2.imwrite(outf.replace('.npz','.jpg'),cv2.resize(o,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,88]); print('seam rows at x=0,300,..:',[int(v) for v in row[::300]],'agreement above',np.nanmedian(u[(np.arange(h)[:,None]<row-20)&know]).round(2),'below',np.nanmedian(l[(np.arange(h)[:,None]>row+20)&know]).round(2))

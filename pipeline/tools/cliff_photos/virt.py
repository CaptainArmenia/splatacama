"""virt.py <work> <out dir> <name>[@e,n,u] ...   a set of pictures turned towards the cliff, one scale, as surround_stereo.py wants them; what today's scene shows there as a first guess"""
import sys, time; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; import visitor, near_keep, numba
W0,out=sys.argv[1:3]; t0=time.time(); s=Src(W0); f,w,h=2400.,1936,1440; os.makedirs(out+'/photos',exist_ok=True); g=visitor.load(S0,'shore/pirca2-05-c3/_s.splat'); numba.set_num_threads(6); rgb=g['rgb'].astype(float); V=[]
for q in sys.argv[3:]:
    n,*t=q.split('@'); to=np.array([float(v) for v in t[0].split(',')]) if t else np.array([40,110,7.]); C=np.asarray(s.L[n][2],float); R=aim(C,to=to); im,ok=s.cut(n,dirs(R,f,w,h)); s.im.clear()
    hsv=im.astype(int); B,G_,Rr=hsv[...,0],hsv[...,1],hsv[...,2]; lum=(.11*B+.59*G_+.3*Rr); skyish=((B>Rr+6)&(lum>105)|(lum>215)&(B>=Rr-3))&ok; skyish=cv2.morphologyEx(skyish.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); lab=cv2.connectedComponents(skyish,connectivity=4)[1]; first=np.argmax(ok,0); top={int(lab[min(first[x]+3,h-1),x]) for x in range(0,w,4) if ok[:,x].any()}-{0}; up=np.isin(lab,list(top)); D=dirs(R,f,w,h); up&=D[...,2]>-.012          # (sky: joins the upper edge, above the sea's horizon)
    cv2.imwrite(f'{out}/photos/{n}.png',im); V.append((n,R,C,up,ok)); 
N=len(V); Rs,ts=np.ascontiguousarray([v[1] for v in V]),np.ascontiguousarray([-v[1]@v[2] for v in V]); I=np.zeros((N,h//2,w//2,3),np.float32); Z=np.zeros((N,h//2,w//2),np.float32)
for a in range(0,N,6): b=slice(a,min(a+6,N)); near_keep.pictures(g['enu'],g['cov6'],g['opacity'],rgb,Rs[b].copy(),ts[b].copy(),f/2,w/4,h/4,w//2,h//2,np.array([255.,0,255]),I[b],Z[b],False)
clear=np.stack([cv2.resize(v[3].astype(np.uint8)*255,(w//2,h//2),interpolation=cv2.INTER_AREA) for v in V]); np.savez(f'{out}/model_depth.npz',depth=Z.astype(np.float16),clear=clear); orig=np.array([[f,f,w/2,h/2,0,0,0,0]]*N); np.savez(f'{out}/cameras.npz',names=np.array([v[0]+'.png' for v in V]),R=Rs,C=np.array([v[2] for v in V]),orig=orig,size=np.array([[w,h]]*N),F=f,W=w,H=h,photos=os.path.abspath(out+'/photos'),centre=np.zeros(3))
np.savez_compressed(f'{out}/ok.npz',ok=np.packbits(np.stack([v[4] for v in V]),axis=-1),sky=np.packbits(np.stack([v[3] for v in V]),axis=-1)); O=[]
for k,v in enumerate(V):
    a=cv2.resize(cv2.imread(f'{out}/photos/{v[0]}.png'),(484,360),interpolation=cv2.INTER_AREA); m=cv2.resize(v[3].astype(np.uint8),(484,360))>0; a[m]=(.5*a[m]+[0,0,128]).astype(np.uint8); b=cv2.resize(np.clip(I[k],0,255).astype(np.uint8)[...,::-1],(484,360),interpolation=cv2.INTER_AREA); cv2.putText(a,v[0],(6,20),0,.6,(0,255,255),2); O.append(np.vstack([a,b]))
while len(O)%4: O.append(np.zeros_like(O[0]))
cv2.imwrite(out+'/look.jpg',np.vstack([np.hstack(O[k:k+4]) for k in range(0,len(O),4)]),[1,85]); print(N,'pictures',round(time.time()-t0),'s')

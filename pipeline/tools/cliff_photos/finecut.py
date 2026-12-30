"""finecut.py <work> <out folder> <name>@bearing,elevation,f,w,h ...   finer straight pictures of the best photos: name.png, name.npz (R, C, f, ok, sky)"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *
W0,out=sys.argv[1:3]; s=Src(W0)
for q in sys.argv[3:]:
    n,t=q.split('@'); tag=n; b,e,f,w,h=[float(v) for v in t.split(',')]; w,h=int(w),int(h); C=np.asarray(s.L[n][2],float); R=aim(C,b=b,e=e); D=dirs(R,f,w,h); im,ok=s.cut(n,D,fout=f,soft=False if n.startswith('pano') else True); s.im.clear(); I=im.astype(int); B,G_,Rr=I[...,0],I[...,1],I[...,2]; lum=.11*B+.59*G_+.3*Rr; sk=((B>Rr+6)&(lum>105)|(lum>215)&(B>=Rr-3))&ok; sk=cv2.morphologyEx(sk.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); lab=cv2.connectedComponents(sk,connectivity=4)[1]; first=np.argmax(ok,0); top={int(lab[min(first[x]+3,h-1),x]) for x in range(0,w,4) if ok[:,x].any()}-{0}; up=np.isin(lab,list(top))&(D[...,2]>-.012)
    cv2.imwrite(f'{out}/{tag}.png',im); np.savez_compressed(f'{out}/{tag}.npz',R=R,C=C,f=f,ok=ok,sky=up); ys,xs=np.nonzero(ok&~up); print(tag,'pos',C.round(2),'land in x',xs.min(),xs.max(),'y',ys.min(),ys.max())

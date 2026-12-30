"""edge.py <tiles dir> <points.npz> <out.jpg> <view name> ...   (from the pipeline's folder, with tools/uvp.sh)   what near_fit.py leaves out of a photo's lesson as ground seen edge-on (red), beside the photo and the directions of the given points. Views are named as in <tiles dir>/images, e.g. DJI_0022_w.JPG"""
import numpy as np, numba as nb, cv2, re
src=open('tools/near_fit.py').read().split('\n'); a_=next(i for i,l in enumerate(src) if l.startswith('def onto'))-1; b_=next(i for i,l in enumerate(src) if l.startswith('def flat_on')); e_=b_+1
while src[e_].startswith(' ') or not src[e_].strip(): e_+=1
exec('\n'.join(src[a_:e_]).replace('cache=True','cache=False'))
import sys; TD,PT,OUT,*VW=sys.argv[1:]; z=np.load(f'{TD}/views.npz'); N=[str(n) for n in z['names']]; R,C,f=z['R'],z['C'],z['f']; w,h=map(int,z['size']); P=np.load(PT); X=P['p'].astype(float); nr=P['n'].astype(float); n_=len(X); uv=np.zeros((n_,2),np.float32); dep=np.zeros(n_,np.float32); cos=np.zeros(n_,np.float32); best=np.zeros(n_,np.float32)
fv=[float(v) for v in f]
for i in range(len(N)): onto(X,nr,R[i],C[i],fv[i],w,h,8,uv,dep,cos); m=dep>0; best[m]=np.maximum(best[m],fv[i]*np.maximum(cos[m],0)/dep[m])
edge,worse=.12,4.; rows=[]
for n in VW:
    i=N.index(n); onto(X,nr,R[i],C[i],fv[i],w,h,8,uv,dep,cos); bad,good=flat_on(uv,dep,cos,fv[i],best,w,h,8,edge,worse); m=cv2.morphologyEx((bad>2*good).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); im=cv2.imread(f'{TD}/images/{n}'); M=cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST)>0; im2=im.copy(); im2[M]=(im2[M]*.35+np.array([0,0,255])*.65).astype(np.uint8); nm=np.zeros_like(im); o=np.argsort(-dep); o=o[dep[o]>0]; u,v=uv[o,0].astype(int),uv[o,1].astype(int); c=((nr[o][:,[2,1,0]]*.5+.5)*255).astype(np.uint8)
    for du in range(-2,3):
        for dv in range(-2,3): nm[(v+dv).clip(0,h-1),(u+du).clip(0,w-1)]=c
    rows.append(np.hstack([cv2.resize(q,(w//2,h//2),interpolation=cv2.INTER_AREA) for q in (im,im2,nm)])); print(n,'covered',m.mean().round(3))
cv2.imwrite(OUT,np.vstack(rows),[1,85])

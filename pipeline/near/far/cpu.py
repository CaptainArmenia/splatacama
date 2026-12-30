"""cpu.py <scene> <out.jpg> "<e,n,u>e,n,u>@x0,y0,x1,y1" ... -- <a.splat> <b.splat> ...   splat files alone, drawn by the processor on magenta (what shines through), side by side; parts of a 16:9 view, 50 degrees high; Z=1600 pixels wide each"""
import os, sys; sys.path.insert(0,'tools'); import numpy as np, visitor, cv2
s,out,*A=sys.argv[1:]; k=A.index('--'); V,F=A[:k],A[k+1:]; W=int(os.environ.get('Z','1300')); R=[]
G=[visitor.load(s,f) for f in F]
for v in V:
    v,c=(v.split('@')+['0,0,1,1'])[:2]; a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); x0,y0,x1,y1=(float(x) for x in c.split(',')); ww=int(W/(x1-x0)); hh=int(ww*9/16); Rc,tc,fl,cx,cy=visitor.camera(a,b,ww,hh); w,h=W,int((y1-y0)*hh); row=[]
    for g in G:
        im,T,*_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],np.ones(len(g['enu']),bool),Rc,tc,fl,cx-x0*ww,cy-y0*hh,w,h,.3,0.); T=np.asarray(T); im=np.asarray(im,float); im=im+T[...,None]*np.array([255,0,255.]); row.append(im.clip(0,255).astype(np.uint8)[...,::-1])
    R.append(np.hstack(row))
m=max(r.shape[1] for r in R); cv2.imwrite(out,np.vstack([cv2.copyMakeBorder(r,0,6,0,m-r.shape[1],cv2.BORDER_CONSTANT) for r in R]),[1,88])

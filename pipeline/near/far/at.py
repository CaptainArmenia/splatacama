"""at.py <scene> <a.splat[,b.splat]> <out.jpg> <photo>:<x0,y0,x1,y1 shares> ...  [S=2]   splats alone (on magenta), drawn by the processor from a photo's own place, beside the photo (straightened, S x the depth maps' size)"""
import sys,os; sys.path.insert(0,'tools'); import cv2, numpy as np, visitor; from shore_lib import Shore
s,fs,out,*V=sys.argv[1:]; E=Shore(s); S=float(os.environ.get('S','2')); F=E.F*S; G=[visitor.load(s,f) for f in fs.split(',')]; rows=[]
for v in V:
    i,b=v.split(':'); i=int(i); x0,y0,x1,y1=map(float,b.split(',')); W,H=int((x1-x0)*E.W*S),int((y1-y0)*E.H*S); cx,cy=E.W*S/2-x0*E.W*S,E.H*S/2-y0*E.H*S
    X,Y=np.meshgrid((np.arange(W)+.5-cx)/F,(np.arange(H)+.5-cy)/F); c=E.c; im=cv2.imread(os.path.join(str(c['photos']),E.names[i])); fx,fy,ox,oy,k1,k2,p1,p2=c['orig'][i]; r2=X*X+Y*Y; rad=1+k1*r2+k2*r2*r2; u=fx*(X*rad+2*p1*X*Y+p2*(r2+2*X*X))+ox; w=fy*(Y*rad+p1*(r2+2*Y*Y)+2*p2*X*Y)+oy; ph=cv2.remap(im,(u-.5).astype(np.float32),(w-.5).astype(np.float32),cv2.INTER_LINEAR); r=[ph]
    for g in G:
        R=np.ascontiguousarray(E.R[i]); t=np.ascontiguousarray(-R@E.C[i]); keep=np.ones(len(g['enu']),bool); q,T,*_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],keep,R,t,F,cx,cy,W,H,.3,.01); q=q*(1 if g['rgb'].max()>1.5 else 255)+T[...,None]*np.array([200,0,200.]); r.append(q.clip(0,255).astype(np.uint8)[...,::-1])
    cv2.putText(r[0],f'photo {i}',(8,24),0,.7,(0,0,255),2); st=np.hstack if H>W*.7 else np.vstack; rows.append(st([q for k,q_ in enumerate(r) for q in ([q_] if k==len(r)-1 else [q_,np.full((H,6,3) if H>W*.7 else (6,W,3),255,np.uint8)])]))
w=int(os.environ.get('WIDTH','1800')); rows=[cv2.resize(r,(w,int(r.shape[0]*w/r.shape[1])),interpolation=cv2.INTER_AREA) for r in rows]; cv2.imwrite(out,np.vstack(rows),[1,90]); print(out,[r.shape for r in rows])

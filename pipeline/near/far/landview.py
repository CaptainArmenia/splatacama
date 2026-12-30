"""landview.py <scene> <version> <out.jpg> " <view>" ... [-- <above picture>[@s0,s1] ...]   the painted land alone, without splats or sky, as the app shows it from high up: drawn with the processor in 3 s, 2 GB, so it can run beside a training
One row a view, one column a picture from above: first the version's own, then those given after -- (any other _above.webp of the same land; @.05,.1: the sines of the two angles between which the app goes over to it; by itself .015,.035 with "aboveFar" in the version's .json, else .05,.1). For the ground beyond the splats, from 15 m up. A view is " e,n,u>e,n,u" as elsewhere.
Single columns can show small teeth behind a far crest that the app doesn't: it goes from column to column by distance, the app by the sheet's rows."""
import json, os, sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *(["..", "..", "tools"] if os.path.basename(os.path.dirname(os.path.abspath(__file__))) == "far" else [".."]))); import numpy as np, cv2, numba as nb, visitor
from shore_lib import Land
t0=time.time(); A=f'{visitor.WORK}/env2/app'; scene,v,out=sys.argv[1:4]; site=visitor.site(scene); k=sys.argv.index('--') if '--' in sys.argv else len(sys.argv); V=sys.argv[4:k]; L=Land(A,f'{site}_land_{v}'); far=json.load(open(f'{A}/{site}_land_{v}.json')).get('aboveFar'); P=[f'{A}/{site}_land_{v}_above.webp']+sys.argv[k+1:]; T=cv2.imread(f'{A}/{site}_land_{v}_land.webp').astype(np.float32)
M=1400; lr=np.linspace(np.log(4),np.log(30000),M); G=np.exp(lr); Zg=np.stack([np.interp(G,L.R[:,j],L.Z[:,j]) for j in range(L.cols)],1).astype(np.float32); Rg=np.stack([np.interp(G,L.R[:,j],L.row[:,j]) for j in range(L.cols)],1).astype(np.float32)
@nb.njit(parallel=True,fastmath=True,cache=True)
def march(Zg,Rg,eye,d,l0,dl):
    H,W=d.shape[:2]; o=np.full((H,W,4),-1.,np.float32); M,C=Zg.shape
    def at(Q,x,y):
        r=np.sqrt(x*x+y*y); q=(np.log(max(r,4.1))-l0)/dl; i=min(int(q),M-2); f=q-i; b=(np.arctan2(x,y)/(2*np.pi)%1.)*C; j=int(b); g=b-j; j%=C; jj=(j+1)%C
        return (Q[i,j]*(1-g)+Q[i,jj]*g)*(1-f)+(Q[i+1,j]*(1-g)+Q[i+1,jj]*g)*f
    for y in nb.prange(H):
        for x in range(W):
            a,b,c=d[y,x]; s=2.; last=s
            while s<25000:
                X,Y,Z=eye[0]+a*s,eye[1]+b*s,eye[2]+c*s
                if Z<at(Zg,X,Y):
                    lo,hi=last,s
                    for _ in range(12):
                        m=(lo+hi)/2; X,Y,Z=eye[0]+a*m,eye[1]+b*m,eye[2]+c*m
                        if Z<at(Zg,X,Y): hi=m
                        else: lo=m
                    X,Y=eye[0]+a*hi,eye[1]+b*hi; o[y,x,0]=(np.arctan2(X,Y)/(2*np.pi))%1.; o[y,x,1]=at(Rg,X,Y); o[y,x,2]=max(eye[2]-at(Zg,X,Y),.4)/hi; o[y,x,3]=np.sqrt(X*X+Y*Y); break
                last=s; s+=max(.25,s*.006)
    return o
W,H=1100,619; rows=[]; cols=[]
for p in P:
    f,*q=p.split('@'); q=[float(t) for t in q[0].split(',')] if q else [.015,.035] if far else [.05,.1]; cols.append((cv2.imread(f).astype(np.float32),q,f.split('/')[-1]))
for w_ in V:
    p,t=(np.array([float(x) for x in y.split(',')]) for y in w_.strip().split('>')); w=t-p; w/=np.linalg.norm(w); r=np.cross(w,[0,0,1.]); r/=np.linalg.norm(r); up=np.cross(r,w); F=H/2/np.tan(np.radians(25)); yy,xx=np.mgrid[0:H,0:W]; d=w*F+r*(xx[...,None]+.5-W/2)-up*(yy[...,None]+.5-H/2); d/=np.linalg.norm(d,axis=2,keepdims=True); o=march(Zg,Rg,p,d,lr[0],lr[1]-lr[0]); hit=o[...,0]>=0; line=[]
    h_,w2=T.shape[:2]; mx,my=(o[...,0]*w2-.5).astype(np.float32),(o[...,1]*h_-.5).astype(np.float32); sm=lambda e,a,b: (lambda t: t*t*(3-2*t))(np.clip((e-a)/(b-a),0,1))
    def look(I): 
        hh,ww=I.shape[:2]; return cv2.remap(I,mx*ww/w2,my*hh/h_,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    first=look(T)
    for I,q,n in cols:
        k_=sm(sm(o[...,2],*q),.35,.65)[...,None]; c=first*(1-k_)+look(I)*k_; c[~hit]=(235,225,215); c[o[...,3]<18]=(120,120,120); c=c.clip(0,255).astype(np.uint8).copy(); cv2.putText(c,f'{n} {q}  {w_}',(8,16),0,.45,(0,0,255),1); line.append(c)
    rows.append(np.hstack(line))
cv2.imwrite(out,np.vstack(rows),[1,90]); print(out,np.vstack(rows).shape,round(time.time()-t0,1),'s')

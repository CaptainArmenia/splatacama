"""votes.py <scene> <photo> <e0,n0,e1,n1>   a photo's measured places within a box on the plan: how the other photos vote (measured there too, looked through, something before it), photo by photo"""
import sys; sys.path.insert(0,'tools'); import numpy as np, cv2; from shore_lib import Shore
s,q,box=sys.argv[1:4]; e0,n0,e1,n1=map(float,box.split(',')); E=Shore(s); i=next(k for k,n in enumerate(E.names) if q in n); L=lambda k: np.load(f"{E.D}/stereo_full/{E.names[k]}.npz")["depth"].astype(np.float32); d=L(i); ker=np.ones((3,3),np.uint8); lo,hi=cv2.erode(d,ker),cv2.dilate(d,ker); P=np.stack([E.X*d,E.Y*d,d],-1)@E.R[i]+E.C[i]; m=(P[...,0]>e0)&(P[...,0]<e1)&(P[...,1]>n0)&(P[...,1]<n1)&(d>0)&(E.mask(i)==0); sm=m&(hi-lo<.05*d); print(f"{E.names[i]}: {m.sum()} pixels in the box, {sm.sum()} smooth; heights {np.percentile(P[sm][:,2],[5,50,95]).round(2)}, {np.linalg.norm(P[sm].mean(0)-E.C[i]):.0f} m away")
X=P[sm]; A=np.zeros(len(X),int); T=np.zeros(len(X),int); b=E.beside(i,E.have)
for j in E.have:
    if j==i: continue
    x=(X-E.C[j])@E.R[j].T; z=x[:,2]; ok=z>2; u=np.full(len(X),-1); v=u.copy(); u[ok]=(x[ok,0]/z[ok]*E.F+E.W/2); v[ok]=(x[ok,1]/z[ok]*E.F+E.H/2); ok&=(u>=0)&(v>=0)&(u<E.W)&(v<E.H)
    if ok.sum()<.05*len(X): continue
    e=np.zeros(len(X)); e[ok]=L(j)[v[ok],u[ok]]; mk=np.zeros(len(X),int); mk[ok]=E.mask(j)[v[ok],u[ok]]; ag=ok&(mk==0)&(e>0)&(np.abs(e-z)<np.minimum(.02*z,.5)); th=ok&((mk>0)|(e>1.05*z)); fr=ok&(e>0)&(e<.95*z)&(mk==0); A+=ag; T+=th; g=(e[ok&(e>0)]/z[ok&(e>0)]); print(f"  {E.names[j][4:8]}{'*' if j in b else ' '} {z[ok].mean():5.1f} m: sees {ok.mean():4.0%}, same {ag.sum()/ok.sum():4.0%}, through {th.sum()/ok.sum():4.0%}, before it {fr.sum()/ok.sum():4.0%}; its depth / the place's {np.percentile(g,[10,50,90]).round(3) if len(g) else ''}")
print("same:",np.bincount(A.clip(0,8)),"through:",np.bincount(T.clip(0,8)),f"accepted by the second look {((A>=1)&(2*T<=A)).mean():.0%}")

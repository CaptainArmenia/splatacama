"""prev.py <scene> <points.npz> <land version> <live.splat or -> <out.jpg> "<e,n,u>e,n,u>[@x0,y0,x1,y1]" ...   before any training: the new points, the painted ground in its colours and (within the zone they keep) the live splats, as plain discs; what the finished scene will be put together from. 50 degrees high"""
import sys, os; sys.path.insert(0,'tools'); import numpy as np, cv2, numba as nb, visitor; from shore_lib import Shore, Land
s,f,ver,live,out,*V=sys.argv[1:]; site=visitor.site(s); A=f"{visitor.WORK}/env2/app"; E=Shore(s); L=Land(A,f"{site}_land_{ver}"); z=np.load(f); P=[z['p'].astype(float)]; S=[z['s'].astype(float)]; K=[z['k'].astype(np.float32)]
T=cv2.imread(f"{A}/{site}_land_{ver}_land.webp")[...,::-1]; H,W=T.shape[:2]; inn=L.inner; R_,Z_,row=L.R[inn:],L.Z[inn:],L.row[inn:]; C=L.cols; k=np.flatnonzero(R_[:-1].min(1)<240)
fr=np.linspace(0,1,7)[:-1]; cf=np.linspace(0,1,5)[:-1]
for g in cf:
    c0=np.arange(C); c1=(c0+1)%C; mix=lambda M: M[:,c0]*(1-g)+M[:,c1]*g; r,zz,rw=mix(R_),mix(Z_),mix(row); th=(c0+g)/C*2*np.pi
    for a in fr:
        rr=r[k]*(1-a)+r[k+1]*a; hh=zz[k]*(1-a)+zz[k+1]*a; ww=rw[k]*(1-a)+rw[k+1]*a; P.append(np.stack([(rr*np.sin(th)).ravel(),(rr*np.cos(th)).ravel(),hh.ravel()],1)); d=(r[k+1]-r[k])/6; S.append(np.maximum(d,rr*2*np.pi/C/4).ravel()*1.25); u=((c0+g)/C*W).astype(int)%W; K.append(T[(ww*H).astype(int).clip(0,H-1),np.broadcast_to(u,ww.shape)].reshape(-1,3).astype(np.float32))
if live!='-':
    g=visitor.load(s,live); good=np.load(f"{E.D}/shore_zone.npz"); b=float(good['half']); G=good['good']; e=g['enu']; r=np.hypot(e[:,0],e[:,1]); m=(g['opacity']>.4)&(r<120); m&=G[(e[:,0]+b).astype(int).clip(0,len(G)-1),(e[:,1]+b).astype(int).clip(0,len(G)-1)]; P.append(e[m]); S.append(np.sort(g['sig'][m],1)[:,1]*2); K.append(g['rgb'][m].astype(np.float32))
p,q_,k_=np.concatenate(P),np.concatenate(S),np.concatenate(K)
@nb.njit(cache=True)
def draw(q,s,k,F,W,H,cx,cy):
    d=np.full((H,W),1e9,np.float32); o=np.zeros((H,W,3),np.float32); o[...,0]=150; o[...,1]=185; o[...,2]=215
    for i in range(len(q)):
        if q[i,2]<1: continue
        u=q[i,0]/q[i,2]*F+cx; v=q[i,1]/q[i,2]*F+cy; r=min(max(.75*s[i]/q[i,2]*F,.6),60)
        for b in range(max(int(v-r),0),min(int(v+r)+1,H)):
            for a in range(max(int(u-r),0),min(int(u+r)+1,W)):
                if q[i,2]<d[b,a]: d[b,a]=q[i,2]; o[b,a]=k[i]
    return o
R=[]
for v in V:
    v,c=(v.split("@")+["0,0,1,1"])[:2]; x0,y0,x1,y1=(float(x) for x in c.split(",")); Z=1/(x1-x0); w_,h_=1280,int(720*(y1-y0)*Z); a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); w=b-a; w/=np.linalg.norm(w); r=np.cross(w,[0,0,1.]); r/=np.linalg.norm(r); q=(p-a)@np.stack([r,-np.cross(r,w),w]).T; R.append(draw(q,q_,k_,360/np.tan(np.radians(25))*Z,w_,h_,(.5-x0)*1280*Z,(.5-y0)*720*Z))
h=max(r.shape[0] for r in R); R=[cv2.copyMakeBorder(r,0,h-r.shape[0],0,0,cv2.BORDER_CONSTANT) for r in R]; R+=[np.zeros_like(R[0])]*(len(R)%2); cv2.imwrite(out,np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)])[...,::-1].clip(0,255).astype(np.uint8),[1,88])

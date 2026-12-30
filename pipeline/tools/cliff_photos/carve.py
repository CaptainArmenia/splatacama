"""carve.py <work> <mono dir> <version>: the painted ground may not stand before a surface a fine picture shows: each point of the mesh goes down until no line of sight is blocked by it (bearings 10 to 62 from the photos' place)"""
import sys; sys.path.insert(0,sys.argv[1]+'/..'); from tilelib import *; from shore_lib import Land
W0,M,V=sys.argv[1:4]; A='env2/app'; L=Land(A,'pirca2-05_land_'+V); s=Src(W0); EYE=np.array([-8.2,6.2,2.9]); th=np.arange(L.cols)/L.cols*2*np.pi; X,Y=L.R*np.sin(th),L.R*np.cos(th); b=np.degrees(np.arctan2(X-EYE[0],Y-EYE[1])); r=np.hypot(X-EYE[0],Y-EYE[1]); I=np.nonzero((b>17)&(b<62)&(r>42)&(r<230)&~L.ins&~L.wet); x,y,z0=X[I],Y[I],L.Z[I]; E=[]
for n in ('o0188','panou','panol','c0011','panob'):
    q=np.load(f'{M}/{n}.npz'); dd=np.load(f'{M}/{n}_fit.npz')['dist']; h,w=dd.shape; D=dirs(q['R'],float(q['f']),w,h); wet=water(s,n,D,cv2.imread(f'{M}/{n}.png')); e=np.where(blind(n,D)|~q['ok'],0,np.where(q['sky'],1e4,np.where(wet,0,dd))).astype(np.float32); E.append((q['R'],q['C'],float(q['f']),cv2.erode(e,np.ones((5,5),np.uint8)),h,w))
z=z0.copy(); todo=np.ones(len(z),bool); low=-2.9
for k in range(140):
    i=np.flatnonzero(todo); P=np.c_[x[i],y[i],z[i]]; bad=np.zeros(len(i),bool)
    for R,C,f,e,h,w in E:
        c=(P-C)@R.T; rr=np.linalg.norm(c,axis=1); zc=np.maximum(c[:,2],.1); u,v=(c[:,0]/zc*f+w/2).astype(int),(c[:,1]/zc*f+h/2).astype(int); g=(c[:,2]>1)&(u>=0)&(v>=0)&(u<w)&(v<h); bad[g]|=e[v[g],u[g]]>1.012*rr[g]+.3
    bad&=z[i]>low; z[i[bad]]=np.maximum(z[i[bad]]-.2,low); todo[i[~bad]]=False
    if not bad.any(): break
z=np.where(z0-z>.01,np.maximum(z-.25,low),z); dz=z0-z; m=dz>.05; print(f'{V}: {m.sum()} of {len(z)} points of the mesh lowered, half by {np.median(dz[m]) if m.any() else 0:.1f} m, at most {dz.max():.1f}'); j=np.argsort(-dz)[:8]; print([(round(float(x[a]),1),round(float(y[a]),1),round(float(z0[a]),1),round(float(z[a]),1)) for a in j]); Zn=L.Z.copy(); Zn[I]=z; L.Z=Zn; L.save('pirca2-05_land_'+V)

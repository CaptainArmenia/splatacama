"""mirrored.py: what no photo shows but a visitor could see past an edge: filled with moved copies of the real rock and floor beside it. Made up (the rock is real, the place is not)."""
import json,math,sys; import numpy as np, cv2, near_keep
def frame(scene='pirca2-05-c3'):
    cfg=json.load(open('scenes.json'))[scene]; k=.8/cfg['diameter']; h=math.radians(cfg['heading']); return k,np.array([[math.cos(h),0,math.sin(h)],[0,1,0],[-math.sin(h),0,math.cos(h)]])@np.array([[1,0,0],[0,0,-1],[0,1,0.]])
def eyes(scene,aim,to=(45.,122.,6.),f=1700.,w=1500,h=700):
    from tilelib import dirs; O=[]
    for e in ((-22.02,-1.,4.53),(-23.3,2.5,4.3),(-19.,-10.,3.6),(-12.,-18.,4.),(-21.5,4.,3.6),(-22.5,-2.,11.),(-20.,-9.,16.),(-9.,-20.,9.)): e=np.array(e); O.append((e,aim(e,to=np.array(to)),f,w,h))
    return O
def depth(g,E,far=0.):          # how far away the scene is, for each eye (0: nothing there)
    Z=[]
    for e,R,f,w,h in E:
        x=(g['enu']-e)@R.T; k=np.flatnonzero((x[:,2]>1)&(np.abs(x[:,0])<x[:,2]*(w/2/f+.05))&(np.abs(x[:,1])<x[:,2]*(h/2/f+.05))); I=np.zeros((1,h,w,3),np.float32); z=np.zeros((1,h,w),np.float32); near_keep.pictures(g['enu'][k],g['cov6'][k],g['opacity'][k],np.zeros((len(k),3)),R[None].copy(),(-R@e)[None].copy(),f,w/2,h/2,w,h,np.array([0.,0,0]),I,z,False); Z.append(z[0].copy())
    return Z
def bytes_of(p,c6,rgba,k_,Rv):          # splats from places, spreads (site frame) and the colour bytes
    from scipy.spatial.transform import Rotation
    C=np.zeros((len(p),3,3))
    for q,(i,j) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): C[:,i,j]=C[:,j,i]=c6[:,q]
    ev,V=np.linalg.eigh(Rv@C@Rv.T); V[np.linalg.det(V)<0,:,0]*=-1; q=Rotation.from_matrix(V).as_quat()[:,[3,0,1,2]]; q[q[:,0]<0]*=-1; b=np.zeros((len(p),32),np.uint8); b[:,:12]=((p@Rv.T)*k_).astype(np.float32).view(np.uint8).reshape(-1,12); b[:,12:24]=(np.sqrt(np.maximum(ev,1e-10))*k_).astype(np.float32).view(np.uint8).reshape(-1,12); b[:,24:28]=rgba; b[:,28:]=np.clip((q*128+128).round(),0,255).astype(np.uint8); return b
def copies(cur,src,known,E,moves,low=-2.95,far_=20.,where=None,free=99):
    """cur: enu, cov6, opacity of all that stands; src: enu, cov6, opacity, b of what may be copied; known: [(R, C, f, distance (0 unknown, 1e4 sky))] of the photos; E: the visitors' eyes; moves: metres east, north, up, then degrees turned and share of the height, about (east, north) and the sea"""
    k_,Rv=frame(); out=dict(b=[],enu=[],cov6=[],opacity=[]); cur={q:cur[q] for q in ('enu','cov6','opacity')}; Z=depth(cur,E); n=0; count=0
    for mv in moves:
        e_,n_,u_,th,sq,pe,pn=(list(mv)+[0,1,0,0][len(mv)-3:])[:7] if len(mv)<7 else mv; t=math.radians(th); A=np.array([[math.cos(t),math.sin(t),0],[-math.sin(t),math.cos(t),0],[0,0,sq]]); piv=np.array([pe,pn,-3.]); p=(src['enu']-piv)@A.T+piv+np.array([e_,n_,u_],float); c6=src['cov6']
        if th or sq!=1:
            C=np.zeros((len(p),3,3))
            for q,(i,j) in enumerate(((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))): C[:,i,j]=C[:,j,i]=c6[:,q]
            C=A@C@A.T; c6=np.stack([C[:,i,j] for i,j in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))],1).astype(np.float32)
        ok=p[:,2]>low
        if where is not None: ok&=where(p)
        for R,C,f,d in known:
            h,w=d.shape; x=(p-C)@R.T; r=np.linalg.norm(x,axis=1); zc=np.maximum(x[:,2],.1); u,v=(x[:,0]/zc*f+w/2).astype(int),(x[:,1]/zc*f+h/2).astype(int); g=(x[:,2]>1)&(u>=0)&(v>=0)&(u<w)&(v<h); m=d[v[g],u[g]]; ok[g]&=(m==0)|(r[g]>1.012*m+.25)
        i=np.flatnonzero(ok); seen=np.zeros(len(i),bool); ZZ=[dict(z=a,open=cv2.dilate((a==0).astype(np.uint8),np.ones((5,5),np.uint8))*(np.arange(a.shape[0])[:,None]>np.where((a>0).any(0),(a>0).argmax(0),10**6)[None]+4 if count>=free else True)) for a in Z]; count+=1          # (only where there is nothing behind, or something far behind)
        for (e,R,f,w,h),z in zip(E,ZZ):
            x=(p[i]-e)@R.T; zc=np.maximum(x[:,2],.1); u,v=(x[:,0]/zc*f+w/2).astype(int),(x[:,1]/zc*f+h/2).astype(int); g=(x[:,2]>1)&(u>=0)&(v>=0)&(u<w)&(v<h); o_=z['open']; seen[g]|=(o_[v[g],u[g]]>0)|((z['z'][v[g],u[g]]>0)&(zc[g]<z['z'][v[g],u[g]]-far_))
        i=i[seen]
        if len(i)<30: print('  move',mv,len(i),'- skipped'); continue
        b=bytes_of(p[i],c6[i],src['b'][i,24:28],k_,Rv) if (th or sq!=1) else src['b'][i].copy()
        if not (th or sq!=1): b[:,:12]=((p[i]@Rv.T)*k_).astype(np.float32).view(np.uint8).reshape(-1,12)
        for q,v_ in (('b',b),('enu',p[i]),('cov6',c6[i]),('opacity',src['opacity'][i])): out[q].append(v_)
        cur=dict(enu=np.concatenate([cur['enu'],p[i]]),cov6=np.concatenate([cur['cov6'],c6[i]]),opacity=np.concatenate([cur['opacity'],src['opacity'][i]])); Z2=depth(cur,E); print('  move',mv,f'{len(i):,} splats; pixels covered by eye:',[int(((a==0)&(q>0)).sum()) for a,q in zip(Z,Z2)]); Z=Z2; n+=len(i)
    return ({q:np.concatenate(v) for q,v in out.items()} if n else dict(b=np.zeros((0,32),np.uint8),enu=np.zeros((0,3)),cov6=np.zeros((0,6)),opacity=np.zeros(0))),n

# last touches to files already thinned: 1. splats the new ground hides on the northern slope go (ghosts behind the crest) 2. tufts that hang over the far crown go 3. a far crown of rock that ends in a straight upright cut where a nearer rock hides the rest of it from the photo: its last metres once more, shifted along the ridge, sloping down, below what the photo's place can see (invented). crown.py <hill dir> <land version> <out picture> <file.splat> ...
import sys; sys.path[:0]=[sys.argv[1],'tools']; from shrubs import *; from shore_lib import Land
S,ver,pic,*F=sys.argv[1:]; C=np.load(S+'/shape.npz')['C'].astype(float); cfg=json.load(open('scenes.json'))['pirca2-09-b']; hd=math.radians(cfg['heading']); Rv=np.array([[math.cos(hd),0,math.sin(hd)],[0,1,0],[-math.sin(hd),0,math.cos(hd)]])@np.array([[1,0,0],[0,0,-1],[0,1,0]]); kf=.8/cfg['diameter']; L=Land('env2/app',f'pirca2-09_land_{ver}')
def at(x,y):
    dth=360/L.cols; g=np.hypot(x,y); a=(np.degrees(np.arctan2(x,y))%360)/dth; c=np.round(a).astype(int)%L.cols; return np.array([np.interp(gg,L.R[:,cc],L.Z[:,cc]) for gg,cc in zip(np.ravel(g),np.ravel(c))])
E0=np.array([93.6,-58.7]); U=np.array([-5.9,-1.2]); LEN=np.hypot(*U); u_=U/LEN; n_=np.array([-u_[1],u_[0]]); polar=lambda e:(np.degrees(np.arctan2(e[:,0]-C[0],e[:,1]-C[1]))%360,np.hypot(e[:,0]-C[0],e[:,1]-C[1]))
print('ground along the ridge: ',[(float(t),at(*(E0+u_*t)[:,None]).round(1).tolist()) for t in (-6.,-3.,0.,3.,6.,9.)])
for f in F:
    a=np.fromfile(f,np.uint8).reshape(-1,32); e=(a[:,:12].copy().view('<f4').astype(float)/kf)@Rv; b,d=polar(e); el=np.degrees(np.arctan2(e[:,2]-C[2],d)); s=a[:,12:24].copy().view('<f4').astype(float)/kf; t=(e[:,:2]-E0)@u_; w=(e[:,:2]-E0)@n_
    # 1. under the northern slope   2. hanging over the crown: few others within 45 cm below or beside them
    box=np.flatnonzero((e[:,0]>-14)&(e[:,0]<14)&(e[:,1]>42)&(e[:,1]<75)); gone=np.zeros(len(a),bool); gone[box]=e[box,2]<at(e[box,0],e[box,1])-.45-s[box].max(1); n1=gone.sum()
    from scipy.spatial import cKDTree; cr=np.flatnonzero((d>104.6)&(d<119)&(b>119)&(b<123.7)&(e[:,2]>34)); ss_=np.sort(s[cr],1); from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc_
    T_=cKDTree(e[cr]); pr_=T_.query_pairs(.6,output_type='ndarray'); dd_=np.linalg.norm(e[cr][pr_[:,0]]-e[cr][pr_[:,1]],axis=1); pr_=pr_[dd_<.10+.7*(ss_[pr_[:,0],1]+ss_[pr_[:,1],1])]; lab_=cc_(coo_matrix((np.ones(len(pr_)),(pr_[:,0],pr_[:,1])),(len(cr),)*2),directed=False)[1]; cnt_=np.bincount(lab_); blue=(a[cr,26].astype(float)-a[cr,24]); lum_=a[cr,24:27].mean(1); sky_=(blue>8)&(lum_>85); topz=np.array([np.percentile(e[cr][(np.abs(b[cr]-v)<.12)&~sky_][:,2],96) if ((np.abs(b[cr]-v)<.12)&~sky_).sum()>5 else 99. for v in b[cr]]); bad=(cnt_[lab_]<.04*len(cr))&(e[cr,2]>topz-.35); bad|=sky_&(e[cr,2]>topz-.5); gone[cr[bad]]=True; med=len(np.unique(lab_[bad]))
    print(f'{f}: {n1} under the slope and {bad.sum()} of {len(cr)} hanging over the crown go ({med} clumps)')
    a,e,b,d,el,s,t,w=(v[~gone] for v in (a,e,b,d,el,s,t,w))
    # the near rock's outline as the photo's place sees it
    near=(d>70)&(d<104)&(a[:,27]>120)&(b>123)&(b<131); q=np.arange(123,131,.1); line=np.array([np.percentile(el[near&(np.abs(b-v)<.15)],97) if (near&(np.abs(b-v)<.15)).sum()>5 else 0. for v in q])
    from scipy.ndimage import minimum_filter1d; line=minimum_filter1d(line,3)
    O_,P_,Z_=[],[],[]
    for sh,d0,d1 in ((.50,.10,1.6),(1.,.5,4.4)):
        src=np.flatnonzero((t>-LEN)&(t<.15)&(np.abs(w)<5.5)&(d>104.6)&(a[:,27]>60)&(e[:,2]>31.5)); o=a[src].copy(); p=e[src].copy(); tt=(t[src]+LEN)/LEN; p[:,:2]+=U*sh; p[:,2]-=d0+d1*np.clip(tt,0,1.1)**1.4; p[:,:2]+=n_*(.35 if sh<1 else 0); bb,dd=polar(p); lim=np.interp(bb,q,line)-.12; ee=np.degrees(np.arctan2(p[:,2]-C[2],dd)); ok=(ee<lim)&((p[:,:2]-E0)@u_>(-.4 if sh<1 else .2)); print(f'   shifted {LEN*sh:.1f} m: {ok.sum()} of {len(src)} splats hidden behind the near rock; heights {np.percentile(p[ok,2],[2,50,98]).round(1)}'); O_.append(o[ok]); P_.append(p[ok]); Z_.append(s[src][ok])
    o,p,sz=np.concatenate(O_),np.concatenate(P_),np.concatenate(Z_)
    room=2_000_000-len(a) if len(a)>1_200_000 else 1_000_000-len(a); g=1.
    if len(o)>room: k=np.argsort(-np.sort(sz,1)[:,1:].prod(1))[:room]; g=min(1.5,math.sqrt(len(o)/room)); o,p,sz=o[k],p[k],sz[k]; print(f'   only {room} fit: the largest, {g:.2f} times as wide')
    o[:,:12]=(p@Rv.T*kf).astype('<f4').view(np.uint8).reshape(-1,12); o[:,12:24]=(sz*g*kf).astype('<f4').view(np.uint8).reshape(-1,12); np.concatenate([a,o]).tofile(f.replace('.splat','')+'_c.splat'); print('   now',len(a)+len(o))
import visitor; T=[]
for f in F:
    for v in ('env2',''):
        g=visitor.load('pirca2-09-b',f if v else f.replace('.splat','')+'_c.splat')
        for eye,to in (((-14,14,32),(94,-52,33)),((4,-6,36),(94,-56,33)),((2.74,1.19,6.01),(94,-56,33))):
            R,tc,fl,cx,cy=visitor.camera(np.array(eye,float),np.array(to,float),1100,620); fl*=5; I,Tr,*_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],np.ones(len(g['enu']),bool),R,tc,fl,cx,cy,1100,620,.3,.01); T.append((I+Tr[...,None]*np.array([200,160,130])).clip(0,255).astype(np.uint8)[...,::-1])
n=3; cv2.imwrite(pic,cv2.resize(np.vstack([np.hstack(T[i:i+n]) for i in range(0,len(T),n)]),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,90])

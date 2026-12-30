# one view, the parts of the joined file drawn one by one on plain sand: parts.py <hill dir> <joined> <eye> <to> <out> [zoom]
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor
S,src=sys.argv[1:3]; ey,to=[np.array([float(q) for q in v.split(',')]) for v in sys.argv[3:5]]; out=sys.argv[5]; Z=float(sys.argv[6]) if len(sys.argv)>6 else 1.; g=visitor.load('pirca2-09-b',src); n=len(g['enu']); q=np.load(S+'/placed.npz'); Np=len(q['b']); Nr=(q['own']<0).sum(); hol=len(np.load(S+'/holes.npz')['p']); m3=(np.load(S+'/fine.npz')['kind']==3).sum(); new=np.load(src.replace('.splat','_new.npy')); n0=(~new).sum(); tr=new.sum()-Np-hol-m3; ed=np.cumsum([n0,tr,m3,hol,Np-Nr,Nr]); nm=['own','trained','hidden rock','holes','shrubs','roof']; part=np.searchsorted(ed,np.arange(n),side='right')
R,t,F,cx,cy=visitor.camera(ey,to,900,560); o=[]
for k in [None]+list(range(6)):
    keep=np.ones(n,bool) if k is None else part==k; I,T,_,_,_,_=visitor.draw(g['enu'],g['cov6'],g['opacity'],g['rgb'],keep,R,t,F*Z,cx,cy,900,560,.3,.01); a=(I+T[...,None]*np.array([200,190,180])).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(a,'all' if k is None else nm[k],(8,20),0,.6,(0,0,255),2); o.append(a)
o.append(np.zeros_like(o[0])); cv2.imwrite(out,np.vstack([np.hstack(o[:2]),np.hstack(o[2:4]),np.hstack(o[4:6]),np.hstack(o[6:8])]))

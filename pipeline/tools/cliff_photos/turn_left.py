"""turn_left.py <pieces_left.npz> <out.npz>   the 360 photo's left piece as one camera: turn and place from the patch matches"""
import sys; import numpy as np; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1]); L=z['L']; f=float(z['f']); w,h=[float(v) for v in z['wh']]; R,C=z['R'],z['C']; L=L[L[:,7]>.05]; b=9+np.degrees(np.arctan((L[:,0]+L[:,2]-w/2)/f))
ray=np.c_[(L[:,0]+.5-w/2)/f,(L[:,1]+.5-h/2)/f,np.ones(len(L))]; X=ray*L[:,5:6]; ob=np.c_[(L[:,0]+L[:,2]+.5-w/2)/f,(L[:,1]+L[:,3]+.5-h/2)/f,np.ones(len(L))]; ob/=np.linalg.norm(ob,axis=1,keepdims=True)
right=(b>9)&(b<18.6)&(np.abs(L[:,2]-25)<6)&(np.abs(L[:,3]-9)<6); left=(b<0)&(np.abs(L[:,2]-16)<6)&(np.abs(L[:,3]-22)<6); print('right part',right.sum(),'left part',left.sum(),'distances',np.percentile(L[right,5],[5,50,95]).round(0),np.percentile(L[left,5],[5,50,95]).round(0))
def fit(q,move=True,wt=None):
    T=np.eye(3); t=np.zeros(3); wt=np.ones(len(L)) if wt is None else wt
    for _ in range(6):
        def fun(p): y=(X[q]-p[3:]*move)@(Ro.from_rotvec(p[:3]).as_matrix()@T).T; y/=np.linalg.norm(y,axis=1,keepdims=True); return np.r_[((y-ob[q])*f*wt[q][:,None]).ravel(),p[3:]/.15]
        s=least_squares(fun,np.r_[np.zeros(3),t],loss='soft_l1',f_scale=1.5); T=Ro.from_rotvec(s.x[:3]).as_matrix()@T; t=s.x[3:]*move
    return T,t
def off(T,t): y=(X-t)@T.T; y/=np.linalg.norm(y,axis=1,keepdims=True); return (y-ob)*f
for q,n in ((right,'right part alone, turn only'),(right|left,'both, turn only')):
    T,t=fit(q,False); e=np.linalg.norm(off(T,t),axis=1); print(n,'half within',np.median(e[right]).round(2),np.median(e[left]).round(2),'px (right, left)')
wt=np.ones(len(L)); wt[left]=np.sqrt(right.sum()/left.sum())
for q,n in ((right,'right part alone'),(right|left,'both')):
    T,t=fit(q,True,wt); o=off(T,t); e=np.linalg.norm(o,axis=1); print(n,'half within',np.median(e[right]).round(2),np.median(e[left]).round(2),'px; nine of ten',np.percentile(e[right],90).round(2),np.percentile(e[left],90).round(2),'; moved',np.round(t@R,2),'turned',np.degrees(np.linalg.norm(Ro.from_matrix(T).as_rotvec())).round(2),'deg')
    if n=='both':
        near=(e<3); print('all that fit it:',near.sum(),'; by bearing',[(a,int((near&(b>=a)&(b<a+1)).sum())) for a in range(-9,26) if (near&(b>=a)&(b<a+1)).sum()]); 
np.savez(sys.argv[2],R=T@R,C=C+t@R,names=np.array(['left']))

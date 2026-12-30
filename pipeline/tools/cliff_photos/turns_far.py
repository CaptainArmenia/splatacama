"""turns_far.py <pieces.npz> <turns.npz> <out.npz>   the two large pieces again with the far headland's matches in them: do they fit one camera each?"""
import sys; import numpy as np; from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1]); L=z['L']; f=float(z['f']); w,h=[float(v) for v in z['wh']]; R,C=z['R'],z['C']; L=L[L[:,7]>.06]; T0=np.load(sys.argv[2])
ray=np.c_[(L[:,0]+.5-w/2)/f,(L[:,1]+.5-h/2)/f,np.ones(len(L))]; X=(ray*L[:,5:6]); ob=np.c_[(L[:,0]+L[:,2]+.5-w/2)/f,(L[:,1]+L[:,3]+.5-h/2)/f,np.ones(len(L))]; ob/=np.linalg.norm(ob,axis=1,keepdims=True)
def err(T,t): y=(X-t)@T.T; y/=np.linalg.norm(y,axis=1,keepdims=True); return y-ob
far=L[:,5]>110; up=far&(L[:,0]>800)&(L[:,0]<1100)&(np.abs(L[:,2]+15)<4)&(np.abs(L[:,3]-38)<4); lo=far&(L[:,0]>650)&(L[:,0]<1100)&(np.abs(L[:,2]+13.5)<3)&(np.abs(L[:,3]-13)<4); print('far matches: upper',up.sum(),'lower',lo.sum()); O=[]
for k,extra,name in ((1,up,'upper'),(0,lo,'lower')):
    T=T0['R'][k]@R.T; t=(T0['C'][k]-C)@R.T
    for A,label in ((None,'without the headland'),(extra,'with it')):
        T1,t1=T.copy(),t.copy(); e=np.linalg.norm(err(T1,t1),axis=1)*f; q=(e<4); w_=np.ones(len(L)); 
        if A is not None: q=q|A; w_[A]=6
        for it in range(6):
            def fun(p): y=(X[q]-p[3:])@(Ro.from_rotvec(p[:3]).as_matrix()@T1).T; y/=np.linalg.norm(y,axis=1,keepdims=True); return np.r_[((y-ob[q])*f*w_[q][:,None]).ravel(),p[3:]/.3]
            s=least_squares(fun,np.r_[np.zeros(3),t1],loss='soft_l1',f_scale=1.5); T1=Ro.from_rotvec(s.x[:3]).as_matrix()@T1; t1=s.x[3:]; e=np.linalg.norm(err(T1,t1),axis=1)*f; q=(e<4)|(A if A is not None else False)
        ee=err(T1,t1)*f; near=(e<4)&~far; print(f'{name} piece, {label}: {near.sum()} near matches, half within {np.median(e[near]):.2f} px, nine of ten {np.percentile(e[near],90):.2f}; the headland {np.round(np.median(ee[extra]@np.eye(3),0)[:2],1)} px off (spread {np.round(np.median(np.abs(ee[extra]-np.median(ee[extra],0)),0)[:2],1)}); place moved {np.round(t1@R,2)} m')
    O.append((T1@R,C+t1@R))
np.savez(sys.argv[3],R=np.array([o[0] for o in O]),C=np.array([o[1] for o in O]),names=np.array(['upper','lower']))

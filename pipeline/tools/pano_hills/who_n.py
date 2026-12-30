# who_n.py <splat> <view> x,y ... (pixels of a 1300x760 picture): which part of the joined file draws each spot: old, trained, hidden-rock discs, hole discs, plant copies
import sys; sys.path.insert(0,'tools'); import numpy as np, visitor, os
f,v,*P=sys.argv[1:]; a,b=(np.array([float(x) for x in t.split(',')]) for t in v.split('>')); X=visitor.load('pirca2-09-b',f); W,H=1300,760; R,t,F,cx,cy=visitor.camera(a,b,W,H)
new=np.load(f.replace('.splat','_new.npy')) if os.path.exists(f.replace('.splat','_new.npy')) else np.zeros(len(X['enu']),bool); n0=(~new).sum(); S=os.environ['HS']
al=X['b'][:,27]; sig=np.sort(X['sig'],1); part=np.where(~new,'old',np.where((al==250)&(np.abs(sig[:,2]/np.maximum(sig[:,1],1e-9)-1)<.02),'disc','trained'))
q=X['enu']@R.T+t; z=q[:,2]; ok=z>.3; zc=np.maximum(z,1e-3); u,w=F*q[:,0]/zc+cx,F*q[:,1]/zc+cy; big=X['sig'].max(1)*F/zc*3+2
for s in P:
    px,py=(float(k) for k in s.split(',')); m=np.flatnonzero(ok&(np.abs(u-px)<big)&(np.abs(w-py)<big)); C=X['cov6'][m][:,[0,1,2,1,3,4,2,4,5]].reshape(-1,3,3); C=np.einsum('ij,njk,lk->nil',R,C,R); J=np.zeros((len(m),2,3)); J[:,0,0]=J[:,1,1]=F/z[m]; J[:,0,2]=-F*q[m,0]/z[m]**2; J[:,1,2]=-F*q[m,1]/z[m]**2; c=np.einsum('nij,njk,nlk->nil',J,C,J)+.3*np.eye(2); d=np.stack([px-u[m],py-w[m]],1); e=np.einsum('ni,nij,nj->n',d,np.linalg.inv(c),d); g=np.where(e<9,X['opacity'][m]*np.exp(-.5*e),0); o=np.argsort(z[m]); g=g[o]; T=np.cumprod(np.r_[1,1-g])[:-1]; g=g*T; print(f'{s}: open {np.prod(1-g/np.maximum(T,1e-9)):.0%}', {k:round(float(g[part[m[o]]==k].sum()),2) for k in ('old','trained','disc')})
    for k in np.sort(np.argsort(-g)[:4]):
        i=m[o[k]]
        if g[k]>.03: print(f"   {g[k]:.0%} {part[i]} at {z[i]:.1f} m, {X['enu'][i].round(1)}, {(np.sort(X['sig'][i])*100).round(1)} cm, op {X['opacity'][i]:.2f}, colour {X['b'][i,24:27]}")

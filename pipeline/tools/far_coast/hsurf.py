"""The ground the page draws, as a height for every place (metres in the app's frame), and what of it is made from the satellite only"""
from mesh import *; import cv2
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'; VH=np.array([0.,10.,22.])
M=load(S+'land_v4.bin'); D_=M['d'][INNER:].astype(np.float64); Z_=M['z'][INNER:].astype(np.float32); P_=(M['photo'][INNER:]); Wt=M['water'][INNER:]
# rows lie at their own distances in every column: resample to one list of distances
R=np.exp(np.linspace(np.log(20.),np.log(6000.),900)); col=np.arange(COLS); Zg=np.stack([np.interp(R,D_[:,c],Z_[:,c]) for c in col],1).astype(np.float32); Sg=np.stack([np.interp(R,D_[:,c],(P_[:,c]>=255).astype(float)) for c in col],1).astype(np.float32); Wg=np.stack([np.interp(R,D_[:,c],Wt[:,c].astype(float)) for c in col],1).astype(np.float32)
Zw,Sw,Ww=(np.concatenate([q,q[:,:2]],1) for q in (Zg,Sg,Wg))
def at(e,n,F=Zw):          # bilinear in bearing and log distance
    e,n=np.broadcast_arrays(np.asarray(e,float),np.asarray(n,float)); r=np.hypot(e,n); t=(np.arctan2(e,n)/(2*np.pi)%1)*COLS; y=(np.log(np.maximum(r,20.))-np.log(20.))/(np.log(6000.)-np.log(20.))*899; sh=e.shape; x_,y_=t.ravel().astype(np.float32),y.ravel().astype(np.float32); o=np.empty(x_.size,np.float32)
    for i in range(0,x_.size,30000): o[i:i+30000]=cv2.remap(F,x_[i:i+30000].reshape(-1,1),y_[i:i+30000].reshape(-1,1),cv2.INTER_LINEAR)[:,0]
    return o.reshape(sh)
if __name__=='__main__':
    t=np.exp(np.linspace(np.log(35),np.log(3000),1500))
    for b in range(76,296,6):
        r=np.radians(b); e=VH[0]+t*np.sin(r); n=VH[1]+t*np.cos(r); z=at(e,n); a=np.degrees(np.arctan2(z-VH[2],t)); vis=a>=np.maximum.accumulate(a)-1e-6; s=at(e,n,Sw)>.5; w=at(e,n,Ww)>.5; k=vis&~w; g=np.flatnonzero(k&s); run=np.split(g,np.flatnonzero(np.diff(g)>1)+1) if len(g) else []
        print(b,'crest',round(float(a.max()),2),'at',round(float(t[a.argmax()])),'m | satellite ground in view:',' '.join(f"{t[q[0]]:.0f}-{t[q[-1]]:.0f}m({a[q[0]]:.1f}..{a[q[-1]]:.1f})" for q in run if t[q[-1]]/t[q[0]]>1.02))

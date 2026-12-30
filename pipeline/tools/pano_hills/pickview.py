import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor
S=sys.argv[1]; z=np.load(S+'/bushes.npz'); L,off=z['L'],z['off']; e,c6,op,b=z['enu'],z['cov6'],z['op'],z['b']; sc=L[:,10]/np.maximum(L[:,3],.3)**1.2; od=np.argsort(-sc)[:126]; od=od[np.argsort(L[od,3])]; C=140
for sh in (0,1):
    T=np.full((9*C,14*C,3),(150,165,175),np.uint8)
    for i,k in enumerate(od[sh*63:(sh+1)*63]):
        s=slice(off[k],off[k+1]); en=np.ascontiguousarray(e[s]-L[k,:3]); half=max(L[k,8]*.7,.3)
        for j,sg in enumerate((-1,1)):
            eye=np.array([0,sg*6.*half,3.6*half]); Rc,tc,fl,cx,cy=visitor.camera(eye,[0,0,L[k,4]*.4],C,C,fov=2*math.degrees(math.atan(half/np.linalg.norm(eye)))); I,Tm,_,_,_,_=visitor.draw(en,np.ascontiguousarray(c6[s]),op[s],b[s,24:27].astype(float),np.ones(len(en),bool),Rc,tc,fl,cx,cy,C,C,.3,.01); I=I+Tm[...,None]*np.array([175,165,150]); y,x=i//7*C,(i%7*2+j)*C; T[y:y+C,x:x+C]=I.clip(0,255)[...,::-1]
        cv2.putText(T,f'{int(L[k,11])}',(x-C+3,y+13),0,.45,(255,255,255),1); cv2.putText(T,f'{L[k,3]:.2f}',(x+3,y+13),0,.38,(255,255,255),1); cv2.line(T,(x-C,y),(x-C,y+C),(90,90,90),1)
    cv2.imwrite(f'{S}/pick{sh}.jpg',T,[1,92])
print(len(od))

"""The stock of rocks: pieces of the scene's own splats, each by an outline on the ground; a sheet of them as seen from the north-east, north and north-west (their lit and shaded sides as they are)"""
import sys; sys.path[:0]=['tools']; import numpy as np, cv2, visitor as V
S=__import__('os').environ.get('FAR_COAST','near/pirca2-11/far_coast')+'/'
# name: middle east, north; half widths along its own long and short side; turned by (degrees, against the clock)
ROCK=dict(twin_w=(-13,-60,11,12,0),twin_e=(-1,-58,9,14,0),brown=(-35,-31,4.5,4,0),orange=(5,-29.5,4,4,0),block=(3.2,-14.5,3.6,3.2,0),lone=(56.5,-9.5,4,3.6,0),grey_w=(-12,-13.5,9,5,20),crest_e=(30,-36,9,4.5,-8),crest_m=(18,-37,8,5,0),far=(21,-86,7,6,0),small=(-34,-45,4,3.2,0),low=(-29,-23,4.5,4,0),crest_w=(-15,-31,8,5,0),edge=(3,-41,9,4,0),slab=(23,-60,7,9,0))
if __name__=='__main__':
    m=V.load('pirca2-11-c3','env2/app/pirca2-11_land_v7.splat'); z=np.load(S+'hsrc.npz'); G=z['G']; p=m['enu']; E0,N1=-80.,0.; g=cv2.remap(G,np.zeros((1,1),np.float32),np.zeros((1,1),np.float32),cv2.INTER_LINEAR); R=[]
    for n,(e,nn,a,b,t) in ROCK.items():
        c,s=np.cos(np.radians(t)),np.sin(np.radians(t)); d=p[:,:2]-[e,nn]; u=(d[:,0]*c+d[:,1]*s)/a; v=(-d[:,0]*s+d[:,1]*c)/b; r=np.hypot(u,v); k=np.flatnonzero(r<1.15); gy,gx=(N1-p[k,1]-.5).astype(np.float32),(p[k,0]-E0-.5).astype(np.float32); base=np.concatenate([cv2.remap(G,gx[i:i+30000].reshape(-1,1),gy[i:i+30000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for i in range(0,len(k),30000)]); up=p[k,2]-base; k2=k[(up>-.6)]; h=np.percentile(up,(50,90,99)).round(1); row=[]
        for az in (35,0,-35):          # where the eye is, seen from the rock
            L=max(a,b); zc=float(np.median(p[k2,2])); mid=np.array([e,nn,zc+.6]); eye=mid+90*np.array([np.sin(np.radians(az)),np.cos(np.radians(az)),-.05]); Rc,tc,fl,cx,cy=V.camera(eye,mid,300,200,fov=np.degrees(2*np.arctan(L*1.05/90))); q=V.draw(p[k2],m['cov6'][k2],m['opacity'][k2],m['rgb'][k2],np.ones(len(k2),bool),Rc,tc,fl,cx,cy,300,200,1e9,1e9); row.append(np.clip(q[0]+q[1][...,None]*np.array([150,190,225]),0,255).astype(np.uint8)[...,::-1])
        r_=np.hstack(row).copy(); cv2.putText(r_,f'{n} {2*a:.0f}x{2*b:.0f} m, {len(k2)} up {h}',(4,14),0,.45,(0,0,255),1,cv2.LINE_AA); R.append(r_); print(n,len(k2),h)
    if len(R)%2: R.append(R[0]*0)
    o=np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)]); cv2.imwrite(S+'hrocks.jpg',o,[1,90]); print(o.shape)

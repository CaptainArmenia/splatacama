# section.py <hill dir> <splat> <land version> <out.png> [nine bearings, with commas] [from metre] [pixels a metre]
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *; import visitor; from shore_lib import Land
S,src,ver,out=sys.argv[1:5]; z=np.load(S+'/shape.npz'); C=z['C']; P=z['P'].astype(float); Q=z['Q']; L_=np.load(S+'/lip.npz') if __import__('os').path.exists(S+'/lip.npz') else None; D0,DS=float(z['D0']),float(z['DS']); W=P.shape[0]; g=visitor.load('pirca2-09-b',src); e=g['enu']; La=Land('env2/app',f'pirca2-09_land_{ver}'); panels=[]; BE=[float(v) for v in sys.argv[5].split(',')] if len(sys.argv)>5 else (20,30,40,50,60,70,80,90,100); R0=float(sys.argv[6]) if len(sys.argv)>6 else 8.
d=e[:,:2]-C[:2]; r=np.hypot(d[:,0],d[:,1]); b=np.degrees(np.arctan2(d[:,0],d[:,1]))%360; op=g['opacity']; sc=int(sys.argv[7]) if len(sys.argv)>7 else 14; hw,hh=52*14,17*14; Z0=-5. if sc==14 else 4.5
for be in BE:
    o=np.full((hh,hw,3),255,np.uint8); X=lambda v:((v-R0)*sc); Y=lambda v:(hh-(v-Z0)*sc); m=(np.abs((b-be+180)%360-180)*np.pi/180*r<.25)&(op>.3)&(r>8)&(r<60)
    for q,c in zip(np.stack([X(r[m]),Y(e[m,2])],1),g['rgb'][m]):
        if 0<=q[0]<hw and 0<=q[1]<hh: cv2.circle(o,(int(q[0]),int(q[1])),2,(int(c[2]*.8),int(c[1]*.8),int(c[0]*.8)),-1)
    dd=np.arange(8,60,.1); xx=C[0]+dd*np.sin(np.radians(be)); yy=C[1]+dd*np.cos(np.radians(be)); gr=np.hypot(xx,yy); gc=((np.degrees(np.arctan2(xx,yy))%360)/360*La.cols).astype(int)%La.cols; zz=np.array([np.interp(a_,La.R[:,c_],La.Z[:,c_]) for a_,c_ in zip(gr,gc)]); pts=np.stack([X(dd),Y(zz)],1).astype(int); cv2.polylines(o,[pts.reshape(-1,1,2)],False,(0,0,255),1,cv2.LINE_AA)
    col=int(be*24)%W; di=D0+(np.arange(P.shape[1])+.5)*DS; k=np.isfinite(P[col])&(di<60)
    for a_,z_,q_ in zip(di[k],P[col][k],Q[col][k]): cv2.circle(o,(int(X(a_)),int(Y(z_))),1,((0,160,0),(0,200,0),(255,0,255),(255,120,0))[q_&3],-1)
    cv2.putText(o,f'bearing {be}: splats; red = painted ground; green = terrace seen, blue = hidden, pink = beyond the crest',(6,14),0,.42,(0,0,0),1,cv2.LINE_AA)
    for v in range(10,60,10 if sc==14 else 2): cv2.line(o,(int(X(v)),hh-6),(int(X(v)),hh),(0,0,0),1); cv2.putText(o,str(v),(int(X(v))-8,hh-8),0,.38,(0,0,0),1)
    panels.append(cv2.copyMakeBorder(o,0,4,0,4,cv2.BORDER_CONSTANT,value=(120,120,120)))
rows=[np.hstack(panels[i:i+3]) for i in range(0,9,3)]; cv2.imwrite(out,np.vstack(rows)); print(np.vstack(rows).shape)

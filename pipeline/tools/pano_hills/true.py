# the panorama put right (bend.npz), in true directions: bearing across, height up, 24 a degree; and beside it what is measured there, from its place: distance (0: nothing)
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.ndimage import map_coordinates
S=sys.argv[1]; P=Pano('pirca2-09','~/datasets/pircas360/DJI_0175.JPG').load(); B=np.load(S+'/bend.npz'); q=float(B['q']); ppd=24; e0,e1=-14,22; W,H=360*ppd,(e1-e0)*ppd
b,e=np.meshgrid((np.arange(W)+.5)/ppd,e1-(np.arange(H)+.5)/ppd); iy,ix=((float(B['e1'])-e)*q-.5).clip(0,B['up'].shape[0]-1),(b*q-.5)%B['up'].shape[1]; U,V=(map_coordinates(B[k],[iy,ix],order=1,mode='grid-wrap') for k in ('across','up')); bb,ee=np.radians(b+U),np.radians(e+V); im=P.look(np.stack([np.cos(ee)*np.sin(bb),np.cos(ee)*np.cos(bb),np.sin(ee)],-1),.7); cv2.imwrite(S+'/true.png',im)
def rend(X,extra=None):
    d=X-P.C; r=np.linalg.norm(d,axis=1); bx=np.degrees(np.arctan2(d[:,0],d[:,1]))%360; ey=np.degrees(np.arcsin(d[:,2]/r)); ok=(ey>e0)&(ey<e1)&(r>3); x,y=(bx[ok]*ppd).astype(int)%W,((e1-ey[ok])*ppd).astype(int).clip(0,H-1); o=np.argsort(-r[ok]); Z=np.zeros((H,W),np.float32); Z[y[o],x[o]]=r[ok][o]; return Z
w=np.load('shore/pirca2-09-b/w.npz'); z=np.load('env2/pirca2-09-b/points.npz'); Zw=rend(w['p'][w['firm']].astype(float)); Zp=rend(z['xyz'][z['views']>=3].astype(float)); f=np.load('shore/pirca2-09-b/f.npz'); Zf=rend(f['p'][(f['v']>0)].astype(float))
np.savez_compressed(S+'/true.npz',firm=Zw,points=Zp,shore=Zf,e0=e0,e1=e1,ppd=ppd,C=P.C); print([(k,float((v>0).mean())) for k,v in (('firm',Zw),('points',Zp),('shore',Zf))])
G=cv2.applyColorMap((255*np.clip((np.log(Zp+1e-9)-np.log(15))/(np.log(400)-np.log(15)),0,1)).astype(np.uint8),cv2.COLORMAP_TURBO); m=im.copy(); m[Zp>0]=(.5*im[Zp>0]+.5*G[Zp>0]).astype(np.uint8); cv2.imwrite(S+'/true_look.jpg',cv2.resize(np.vstack([im[:,90*ppd:190*ppd],m[:,90*ppd:190*ppd]]),None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA),[1,88])

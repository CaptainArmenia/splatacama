# the single-photo depths of the panorama's pieces put to metres on the straightened panorama's grid: a line in logarithms against what is measured, then the leftovers carried on smoothly; tested by hiding the measured rock's upper degrees
import sys; sys.path.insert(0,sys.argv[1]); from panolib import *
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt, median_filter
S=sys.argv[1]; T=np.load(S+'/true.npz'); ppd,e0,e1=int(T['ppd']),float(T['e0']),float(T['e1']); H,W=T['points'].shape; Q=2; ppd2=ppd//Q; H2,W2=H//Q,W//Q          # worked at 12 a degree
def down(Z):          # the nearest measured distance in each cell of Q x Q
    z=np.where(Z>0,Z,1e9)[:H2*Q,:W2*Q].reshape(H2,Q,W2,Q).min((1,3)); return np.where(z<1e8,z,0)
MZ=down(T['points']); FZ=down(T['firm']); P=Pano('pirca2-09','~/datasets/pircas360/DJI_0175.JPG'); B=np.load(S+'/bend.npz'); q=float(B['q'])
b,e=np.meshgrid((np.arange(W2)+.5)/ppd2,e1-(np.arange(H2)+.5)/ppd2); iy,ix=((float(B['e1'])-e)*q-.5).clip(0,B['up'].shape[0]-1),(b*q-.5)%B['up'].shape[1]; U,V=(map_coordinates(B[k],[iy,ix],order=1,mode='grid-wrap') for k in ('across','up')); bb,ee=np.radians(b+U),np.radians(e+V); D=np.stack([np.cos(ee)*np.sin(bb),np.cos(ee)*np.cos(bb),np.sin(ee)],-1)
J=json.load(open(S+'/mono/tiles.json')); R={}
for n,t in J.items():
    z=np.load(f'{S}/mono/{n}.npz'); k=[c for c in z.files if c.startswith('d0_')][-1]; m=z[k]; sk=z['s'+k[1:]]; h,w=m.shape; A=np.array(t['R']); c=D@A.T; f=t['f']*w/t['w']; u,v=c[...,0]/c[...,2]*f+w/2-.5,c[...,1]/c[...,2]*f+h/2-.5; ok=(c[...,2]>.1)&(u>2)&(v>2)&(u<w-3)&(v<h-3); g=lambda x:cv2.remap(x.astype(np.float32),np.where(ok,u,0).astype(np.float32),np.where(ok,v,0).astype(np.float32),cv2.INTER_LINEAR)
    edge=np.minimum(np.minimum(u,w-3-u)/w*4,np.minimum(v,h-3-v)/h*4).clip(0,1); R[n]=dict(x=np.where(ok,np.log(np.maximum(g(m),1e-6)/c[...,2].clip(.1)),np.nan),sky=np.where(ok,g(sk),np.nan),w=np.where(ok,edge,0))
sky=np.nanmean(np.stack([r['sky'] for r in R.values()]),0)>.5
